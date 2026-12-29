// Expected approximation ratio of a QAOA state on a complete weighted graph, for run_transfer.py.
//
// H commutes with the global spin flip, so one amplitude per pair {z, -z} is stored: 2^(n-1) amplitudes, 2 GB at
// n = 28. Diagonal energies are rebuilt in cache-sized blocks instead of being stored. Flipping qubit 0 is the same as
// complementing the other n - 1 bits. Needs n >= 13. OpenMP is optional.
#include <algorithm>
#include <cmath>
#include <vector>
#include <limits>

constexpr int B = 12, L = 1 << B;
struct Amp { double r, i; };
inline void rotate(Amp& x, Amp& y, double c, double s) {
    Amp a=x,b=y;
    x={c*a.r+s*b.i,c*a.i-s*b.r};
    y={c*b.r+s*a.i,c*b.i-s*a.r};
}
struct Diagonal {
    int n;
    double w[32][32]={}, low[L]={};
    Diagonal(int size, const double* weights):n(size) {
        for(int i=n-1;i>=0;--i)
            for(int j=i-1;j>=0;--j) w[i][j]=*weights++;
        for(int k=0;k<L;++k)
            for(int i=1;i<B;++i)
                for(int j=0;j<i;++j)
                    low[k]+=(((k>>i)^(k>>j))&1)?-w[i][j]:w[i][j];
    }
    void block(int base,double *v) const {
        double field[32]={};
        for(int i=B;i<n;++i) {
            double z=(base>>i)&1?-1:1;
            for(int j=0;j<i;++j) field[j]+=z*w[i][j];
        }
        v[0]=0;
        for(int i=B;i<n;++i) v[0]+=((base>>i)&1)?-field[i]:field[i];
        for(int i=0;i<B;++i)
            for(int k=0;k<(1<<i);++k) {
                v[k+(1<<i)]=v[k]-field[i];
                v[k]+=field[i];
            }
        for(int k=0;k<L;++k) v[k]+=low[k];
    }
};

// w: original weights, q: weights of the phase separator, both in lexicographic edge order.
// angles: gamma_1..gamma_p (already divided by the standard deviation of the phase Hamiltonian), beta_1..beta_p.
// stats receives the squared norm, the minimum and the maximum of the original energy.
extern "C" double qaoa_ratio(int n,int p,const double *w,const double *q,
                          const double *angles,double *stats) {
    const int N=1<<(n-1);
    const Diagonal exact(n,w), phase(n,q);
    Amp *psi=new Amp[N];
    double init=1/std::sqrt(double(N));
    for(int l=0;l<p;++l) {
        double c=std::cos(angles[p+l]),s=std::sin(angles[p+l]);
        // Mixer rotations on different qubits commute. Do local bits first.
        #pragma omp parallel for schedule(static)
        for(int base=0;base<N;base+=L) {
            double v[L];
            phase.block(base,v);
            for(int k=0;k<L;++k) {
                double a=-angles[l]*v[k],u=std::cos(a),t=std::sin(a);
                Amp b=l?psi[base+k]:Amp{init,0};
                psi[base+k]={b.r*u-b.i*t,b.i*u+b.r*t};
            }
            for(int h=L/2;h;h/=2)
                for(int j=base;j<base+L;j+=2*h)
                    for(int k=j;k<j+h;++k) rotate(psi[k],psi[k+h],c,s);
        }
        #pragma omp parallel
        {
            for(int h=L;h<N;h*=2) {
                #pragma omp for schedule(static)
                for(int j=0;j<N/2;j+=L) {
                    int base=j+(j/h)*h;
                    for(int k=base;k<base+L;++k) rotate(psi[k],psi[k+h],c,s);
                }
            }
            #pragma omp for schedule(static)
            for(int j=0;j<N/2;++j) rotate(psi[j],psi[N-1-j],c,s);
        }
    }
    double total=0,energy=0,lo=std::numeric_limits<double>::infinity(),hi=-lo;
    #pragma omp parallel for reduction(+:total,energy) reduction(min:lo) reduction(max:hi)
    for(int base=0;base<N;base+=L) {
        double v[L];
        exact.block(base,v);
        for(int k=0;k<L;++k) {
            Amp a=psi[base+k];
            double prob=a.r*a.r+a.i*a.i;
            energy+=prob*v[k]; total+=prob;
            lo=std::min(lo,v[k]); hi=std::max(hi,v[k]);
        }
    }
    delete[] psi;
    stats[0]=total;stats[1]=lo;stats[2]=hi;
    return (hi-energy)/(hi-lo);
}
