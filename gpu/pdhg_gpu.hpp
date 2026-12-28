#pragma once
// Batched PDHG on the GPU: the same algorithm as pdhg_batch in src/pdhg.hpp, step by step.
// Differences: the batch width is a runtime number (no template), and scaling is done once per matrix, not per batch.
// Vectors live on the GPU as row * W + l. Per-LP scalars (weights, restart state) stay on the CPU and are sent
// to the GPU only when they change, i.e. after a check.
#include <memory>
#include "pdhg.hpp"
#include "device.hpp"

HD inline double lo_of(double a, double b) { return b < a ? b : a; }  // std::min
HD inline double hi_of(double a, double b) { return a < b ? b : a; }  // std::max
HD inline bool fin(double a) { return a > -INFINITY && a < INFINITY; }

// scaled problem on the GPU, shared by all batches
struct GpuLP {
    const LP& lp;
    int m, n;
    std::vector<double> R, S;
    double tb = 1.0, eta = 0.0, bn = 0.0;  // bn: ||b|| of the KKT test
    std::unique_ptr<SpMat> A, At;
    std::unique_ptr<Buf<double>> l, u, xl, xu, dR, dS, l0, u0, xl0, xu0;  // *0: original, for the KKT test

    explicit GpuLP(const LP& lp_, Opts o = {}) : lp(lp_), m(lp_.A.m), n(lp_.A.n), R(m, 1.0), S(n, 1.0) {
        LP s = lp;
        if (o.geo) geo_mean(s, R, S);
        if (o.ruiz) for (int t = 0; t < 10; t++) rescale(s, R, S, false);
        if (o.pc) rescale(s, R, S, true);
        for (int i = 0; i < m; i++) { s.l[i] /= R[i]; s.u[i] /= R[i]; }
        for (int j = 0; j < n; j++) { s.xl[j] *= S[j]; s.xu[j] *= S[j]; }
        tb = o.bound_obj ? 1 / (1 + bound_norm(s.l, s.u)) : 1.0;
        for (int i = 0; i < m; i++) { s.l[i] *= tb; s.u[i] *= tb; }
        for (int j = 0; j < n; j++) { s.xl[j] *= tb; s.xu[j] *= tb; }
        eta = 0.998 / op_norm(s);
        for (int i = 0; i < m; i++) {
            if (std::isfinite(lp.l[i])) bn += lp.l[i] * lp.l[i];
            if (std::isfinite(lp.u[i]) && lp.u[i] != lp.l[i]) bn += lp.u[i] * lp.u[i];
        }
        bn = std::sqrt(bn);
        A.reset(new SpMat(s.A)); At.reset(new SpMat(s.At));
        auto up = [](const std::vector<double>& v) { return std::unique_ptr<Buf<double>>(new Buf<double>(v)); };
        l = up(s.l); u = up(s.u); xl = up(s.xl); xu = up(s.xu); dR = up(R); dS = up(S);
        l0 = up(lp.l); u0 = up(lp.u); xl0 = up(lp.xl); xu0 = up(lp.xu);
    }
};

inline std::vector<Sol> pdhg_gpu(GpuLP& g, const std::vector<double>& C, int N, double eps = 1e-4,
                                 int max_iter = 1000000, Opts o = {}) {
    const int m = g.m, n = g.n;
    const double tb = g.tb, eta = g.eta, gam = o.gamma;
    typedef std::vector<double> vec;

    // per LP, on the CPU
    vec tc(N), w(N), bw(N), esum(N, 0.0), fpe(N, 0.0), fpe0(N, 0.0), fpe_last(N, INFINITY), cn(N);
    std::vector<int> k(N, 0), id(N);
    std::vector<char> done(N, 0), due0(N, 0), rs(N, 0);
    vec Cs(C.size()), X_h(C.size());
    for (int l = 0; l < N; l++) {
        double cs = 0, co = 0;
        for (int j = 0; j < n; j++) {
            long q = (long)j * N + l;
            Cs[q] = C[q] / g.S[j];
            cs += Cs[q] * Cs[q]; co += C[q] * C[q];
        }
        tc[l] = o.bound_obj ? 1 / (1 + std::sqrt(cs)) : 1.0;
        w[l] = bw[l] = o.bound_obj ? 1.0 : (1 + std::sqrt(co)) / (1 + bound_norm(g.lp.l, g.lp.u));
        cn[l] = std::sqrt(co);
        id[l] = l;
        for (int j = 0; j < n; j++) Cs[(long)j * N + l] *= tc[l];
    }

    const long nN = (long)n * N, mN = (long)m * N;
    Buf<double> bC(Cs), bC0(C), bX(nN), bX0(nN), bXh(nN), bXb(nN), bAtY(nN), bAtYh(nN);
    Buf<double> bY(mN), bY0(mN), bYh(mN), bYb(mN), bAX(mN), bt(std::max(nN, mN));
    Buf<double> bw_(N), btc(N);      // w and tc
    Buf<int> brst(N), bflag(N);      // iteration of the last restart; which LPs restart / which column to keep
    const double *l_ = g.l->p, *u_ = g.u->p, *xl = g.xl->p, *xu = g.xu->p, *R = g.dR->p, *S = g.dS->p;
    const double *l0 = g.l0->p, *u0 = g.u0->p, *xl0 = g.xl0->p, *xu0 = g.xu0->p;
    {
        double *X = bX.p, *X0 = bX0.p, *Y = bY.p, *Y0 = bY0.p;
        gpu_for(n, N, [=] DEV(int j, int, long q) { X[q] = X0[q] = lo_of(hi_of(0.0, xl[j]), xu[j]); });
        gpu_for(m, N, [=] DEV(int, int, long q) { Y[q] = Y0[q] = 0.0; });
    }
    std::vector<int> rst(N, 0);
    int W = N, left = N, due = 0;
    auto send = [&]() { bw_.put(w.data(), W); btc.put(tc.data(), W); brst.put(rst.data(), W); };
    send();
    std::vector<Sol> sol(N);
    const bool halpern = o.halpern;

    for (int it = 0; it < max_iter && left; it++) {
        const bool chk = (it + 1) % o.freq == 0, keep = chk || due;
        double *C_ = bC.p, *C0 = bC0.p, *X = bX.p, *X0 = bX0.p, *Xh = bXh.p, *Xb = bXb.p, *AtY = bAtY.p, *AtYh = bAtYh.p;
        double *Y = bY.p, *Y0 = bY0.p, *Yh = bYh.p, *Yb = bYb.p, *AX = bAX.p;
        const double *dw = bw_.p, *dtc = btc.p;
        const int* drst = brst.p;

        g.At->mul(W, Y, AtY);
        gpu_for(n, W, [=] DEV(int j, int l, long q) {
            const double tau = eta / dw[l], x = X[q];
            const int kl = it - drst[l];
            const double hw = halpern ? (kl + 1.0) / (kl + 2.0) : 1.0;
            const double xh = lo_of(hi_of(x - tau * (C_[q] - AtY[q]), xl[j]), xu[j]);
            const double xb = 2 * xh - x;
            Xb[q] = xb;
            if (keep) Xh[q] = xh;
            X[q] = hw * (gam * xb + (1 - gam) * x) + (1 - hw) * X0[q];
        });
        g.A->mul(W, Xb, AX);
        gpu_for(m, W, [=] DEV(int i, int l, long q) {
            const double sig = eta * dw[l], y = Y[q];
            const int kl = it - drst[l];
            const double hw = halpern ? (kl + 1.0) / (kl + 2.0) : 1.0;
            const double up = y + sig * (l_[i] - AX[q]), dn = y + sig * (u_[i] - AX[q]);
            const double yh = up > 0 ? up : dn < 0 ? dn : 0.0, yb = 2 * yh - y;
            if (keep) { Yh[q] = yh; Yb[q] = yb; }
            Y[q] = hw * (gam * yb + (1 - gam) * y) + (1 - hw) * Y0[q];
        });
        for (int l = 0; l < W; l++) k[l]++;
        if (!keep) continue;

        // fixed point error
        g.At->mul(W, Yh, AtYh);
        std::vector<Vals<2>> fx = gpu_sum<2>(n, W, [=] DEV(int, int, long q) {
            const double d = Xb[q] - Xh[q];
            return Vals<2>{{d * d, d * (AtYh[q] - AtY[q])}};
        });
        std::vector<Vals<1>> fy = gpu_sum<1>(m, W, [=] DEV(int, int, long q) {
            const double d = Yb[q] - Yh[q];
            return Vals<1>{{d * d}};
        });
        for (int l = 0; l < W; l++) {
            fpe[l] = std::sqrt(w[l] * fx[l].v[0] + fy[l].v[0] / w[l] + 2 * eta * fx[l].v[1]);
            if (due0[l]) { fpe0[l] = fpe[l]; due0[l] = 0; due--; }
        }
        if (!chk) continue;

        // KKT test in the original units
        g.A->mul(W, Xh, AX);
        std::vector<Vals<2>> kp = gpu_sum<2>(m, W, [=] DEV(int i, int l, long q) {  // primal residual^2, dual objective
            const double lo = l0[i], up = u0[i], a = AX[q] * R[i] / tb, y = Yh[q] / (R[i] * dtc[l]);
            const double v = a < lo ? lo - a : a > up ? a - up : 0.0;
            return Vals<2>{{v * v, y > 0 ? y * lo : y < 0 ? y * up : 0.0}};
        });
        std::vector<Vals<3>> kd = gpu_sum<3>(n, W, [=] DEV(int j, int l, long q) {  // dual residual^2, both objectives
            const double u = S[j] / dtc[l];
            const double d = (Xb[q] - Xh[q]) / (eta / dw[l]);
            const double rc = (d + C_[q] - AtY[q]) * u + -(d + AtYh[q] - AtY[q]) * u;
            const bool lo = fin(xl0[j]), up = fin(xu0[j]);
            const double lam = lo && up ? rc : lo ? hi_of(rc, 0.0) : up ? lo_of(rc, 0.0) : 0.0;
            return Vals<3>{{(rc - lam) * (rc - lam), C0[q] * (Xh[q] / (S[j] * tb)),
                            lam > 0 ? lam * xl0[j] : lam < 0 ? lam * xu0[j] : 0.0}};
        });
        for (int l = 0; l < W; l++) {
            Sol& s = sol[id[l]];
            s.iters = it + 1; s.w = w[l];
            s.rp = std::sqrt(kp[l].v[0]) / (1 + g.bn);
            s.rd = std::sqrt(kd[l].v[0]) / (1 + cn[l]);
            s.pobj = g.lp.obj_off + kd[l].v[1];
            s.dobj = g.lp.obj_off + kp[l].v[1] + kd[l].v[2];
            s.ok = s.rp <= eps && s.rd <= eps &&
                   std::fabs(s.pobj - s.dobj) <= eps * (1 + std::fabs(s.pobj) + std::fabs(s.dobj));
            if (s.ok) { done[l] = 1; left--; }
        }
        if (!left) break;

        // compaction: unfinished LPs move to columns 0..left-1
        if (left < W) {
            std::vector<int> map;
            for (int l = 0; l < W; l++) if (!done[l]) map.push_back(l);
            bflag.put(map.data(), left);
            const int* dm = bflag.p;
            const int W0 = W;
            auto pack = [&](Buf<double>& b, long rows) {
                const double* from = b.p;
                double* to = bt.p;
                gpu_for(rows, left, [=] DEV(int r, int p, long q) { to[q] = from[(long)r * W0 + dm[p]]; });
                double* back = b.p;
                gpu_for(rows, left, [=] DEV(int, int, long q) { back[q] = to[q]; });
            };
            for (auto* b : {&bC, &bC0, &bX, &bX0, &bXh}) pack(*b, n);
            for (auto* b : {&bY, &bY0, &bYh}) pack(*b, m);
            auto ps = [&](auto& a) { for (int p = 0; p < left; p++) a[p] = a[map[p]]; };
            ps(tc); ps(w); ps(bw); ps(cn); ps(esum); ps(fpe); ps(fpe0); ps(fpe_last); ps(k); ps(rst); ps(due0); ps(id);
            std::fill(done.begin(), done.end(), 0);
            W = left;
            send();
        }
        if (!o.restart) continue;

        // restart decision per LP
        int nrs = 0;
        for (int l = 0; l < W; l++) {
            const double F = fpe[l], F0 = fpe0[l], FL = fpe_last[l];
            fpe_last[l] = F;
            rs[l] = it + 1 == o.freq || F <= 0.2 * F0 || (F <= 0.5 * F0 && F > FL) || k[l] >= 0.36 * (it + 1);
            nrs += rs[l];
        }
        if (!nrs) continue;
        std::vector<Vals<1>> px = gpu_sum<1>(n, W, [=] DEV(int, int, long q) {
            const double d = Xh[q] - X0[q]; return Vals<1>{{d * d}}; });
        std::vector<Vals<1>> py = gpu_sum<1>(m, W, [=] DEV(int, int, long q) {
            const double d = Yh[q] - Y0[q]; return Vals<1>{{d * d}}; });
        std::vector<int> flag(W);
        for (int l = 0; l < W; l++) {
            flag[l] = rs[l];
            if (!rs[l]) continue;
            const double pd = std::sqrt(px[l].v[0]), dd = std::sqrt(py[l].v[0]);
            if (o.pid) {
                if (pd > 1e-16 && dd > 1e-16 && pd < 1e12 && dd < 1e12) {
                    const double e = std::log(dd) - std::log(pd) - std::log(w[l]);
                    esum[l] = 0.3 * esum[l] + e;
                    w[l] *= std::exp(0.99 * e + 0.01 * esum[l]);
                } else { w[l] = bw[l]; esum[l] = 0; }
            }
            fpe_last[l] = INFINITY; k[l] = 0; rst[l] = it + 1; due0[l] = 1; due++;
        }
        bflag.put(flag.data(), W);
        const int* df = bflag.p;
        gpu_for(n, W, [=] DEV(int, int l, long q) { if (df[l]) X0[q] = X[q] = Xh[q]; });
        gpu_for(m, W, [=] DEV(int, int l, long q) { if (df[l]) Y0[q] = Y[q] = Yh[q]; });
        send();
    }
    sync();
    return sol;
}
