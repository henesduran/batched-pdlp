// solve_gpu <file.mps> <delta> <nlp> <chunk>[,chunk...] [eps=1e-4] [maxit=1000000] [freq=200]
// Same LPs and same output lines as `solve many`. Several chunk sizes: the matrix is read and scaled once.
// "time total" is the solve on the GPU; reading and scaling are printed apart.
#include <cstring>
#include <memory>
#include <string>
#include "pdhg_gpu.hpp"

// the same perturbed objectives as bench/solve.cpp (LP 0 is the original)
static std::vector<double> perturb(const LP& lp, double delta, int nl) {
    const int n = lp.A.n;
    std::vector<double> C((long)n * nl);
    std::mt19937 rng(42);
    std::uniform_real_distribution<double> U(-1.0, 1.0);
    for (int j = 0; j < n; j++)
        for (int l = 0; l < nl; l++) C[(long)j * nl + l] = lp.c[j] * (l ? 1 + delta * U(rng) : 1.0);
    return C;
}

int main(int argc, char** argv) {
    if (argc < 5) { fprintf(stderr, "usage: %s file.mps delta nlp chunk[,chunk...] [eps=] [maxit=] [freq=]\n", argv[0]); return 1; }
    const double delta = atof(argv[2]);
    const int nl = atoi(argv[3]);
    double eps = 1e-4;
    int maxit = 1000000;
    Opts o;
    for (int a = 5; a < argc; a++) {
        std::string kv = argv[a], k = kv.substr(0, kv.find('='));
        const double v = atof(kv.substr(kv.find('=') + 1).c_str());
        if (k == "eps") eps = v;
        else if (k == "maxit") maxit = (int)v;
        else if (k == "freq") o.freq = (int)v;
        else { fprintf(stderr, "unknown key %s\n", k.c_str()); return 1; }
    }
    print_device();
    std::string name = argv[1];
    name = name.substr(name.find_last_of('/') + 1);
    name = name.substr(0, name.find('.'));
    const LP lp = read_mps(argv[1]);
    const int n = lp.A.n;
    double t0 = omp_get_wtime();
    GpuLP g(lp, o);
    sync();
    printf("# %s: m %d, n %d, nnz %ld, setup %.3f s\n", name.c_str(), lp.A.m, n, lp.A.nnz(), omp_get_wtime() - t0);
    const std::vector<double> C = perturb(lp, delta, nl);

    // one short solve first, so that the first timed one does not pay for GPU start-up
    { std::vector<double> c0(n); for (int j = 0; j < n; j++) c0[j] = C[(long)j * nl]; pdhg_gpu(g, c0, 1, 0, 50, o); }

    printf("matrix,delta,nlp,chunk,lp,status,iters,pobj,dobj,rp,rd,gap\n");
    for (char* tok = strtok(argv[4], ","); tok; tok = strtok(nullptr, ",")) {
        const int ch = atoi(tok);
        std::vector<Sol> all(nl);
        double t = 0;
        for (int s0 = 0; s0 < nl; s0 += ch) {
            const int k = std::min(ch, nl - s0);
            std::vector<double> Ck((long)n * k);
            for (int j = 0; j < n; j++) for (int l = 0; l < k; l++) Ck[(long)j * k + l] = C[(long)j * nl + s0 + l];
            t0 = omp_get_wtime();
            std::vector<Sol> r = pdhg_gpu(g, Ck, k, eps, maxit, o);
            t += omp_get_wtime() - t0;
            for (int l = 0; l < k; l++) all[s0 + l] = r[l];
        }
        long iters = 0;
        int solved = 0;
        for (int l = 0; l < nl; l++) {
            const Sol& s = all[l];
            iters += s.iters; solved += s.ok;
            printf("%s,%g,%d,%d,%d,%s,%d,%.10g,%.10g,%.3e,%.3e,%.3e\n", name.c_str(), delta, nl, ch, l,
                   s.ok ? "OPTIMAL" : "MAXITER", s.iters, s.pobj, s.dobj, s.rp, s.rd,
                   std::fabs(s.pobj - s.dobj) / (1 + std::fabs(s.pobj) + std::fabs(s.dobj)));
        }
        printf("# chunk %d: time total %.3f s, solved %d/%d, total_lp_iters %ld, per LP-iter %.5f ms\n", ch, t, solved, nl,
               iters, t / iters * 1000);
        fflush(stdout);
    }
    return 0;
}
