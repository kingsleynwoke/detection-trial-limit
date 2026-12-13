// Independent SI implementation for the Paper 3 numerical experiment.
// Inputs: depth and half-length (m), pressure ratio, growth multiplier,
// toughness (MPa sqrt(m)), yield stress (MPa).
#include <algorithm>
#include <cmath>
#include <cstddef>
using std::max;
using std::min;
constexpr double wall=.0159, diameter=.610, pi=3.141592653589793, perYear=1460;
struct Shape {double deep,surface,bulge;};
Shape shape(double a,double c,int geom){
    const double r=min(1.,a/c), x=a/wall, x2=x*x;
    double z=4*c*c/((geom==1?diameter:diameter-wall)*wall);
    double mt=z<=50?sqrt(1+.6275*z-.003375*z*z):.032*z+3.3;
    double ms=(1.-x/mt)/(1.-x);
    double poly=1.13-.09*r+(-.54+.89/(.2+r))*x2+
       (.5-1./(.65+r)+14*pow(1.-r,24))*x2*x2;
    double k=poly*sqrt(pi*a/(1.+1.464*pow(r,1.65)))*(geom==2?1.:ms);
    return {k,k*sqrt(r)*(1.1+.35*x2),ms};
}
extern "C" void grow(long n,const double *in,int steps,int gas,int geom,double hoop,
                     double pressureFactor,double *life,int *flag,int nt,double *times,
                     float *depth,float *length){
#pragma omp parallel for schedule(dynamic,128)
    for(long i=0;i<n;++i){
        auto v=in+6*i;
        double a=v[0],c=v[1],R=v[2],xc=v[3],K=v[4],sy=v[5];
        const double ds=hoop*(1-R),lo=3.5e-14*(1+.4286*R)/(1-R)*pressureFactor,
                     hi=1.5e-11*(1+2*R)/(1-R),mu=min(207./sy,.6);
        auto rate=[&](double k){
            double x=k*sqrt(1000.);
            double air=(x<196?4.8e-18*pow(x,5.1):5.86e-13*pow(x,2.88))*.001;
            if(!gas) return xc*air;
            if(gas==2) return xc*min(lo*pow(k,6.5),hi*pow(k,3.66));
            return xc*max(air,min(lo*pow(k,6.5),hi*pow(k,3.66)));
        };
        auto margin=[&](Shape f){
            double l=hoop*f.bulge/sy, lim=(1.+531./448.)/2;
            return min((.3+.7*exp(-mu*pow(l,6)))/sqrt(1+.5*l*l)-hoop*f.deep/K,(lim-l)/lim);
        };
        if(nt){depth[i*nt]=a;length[i*nt]=c;}
        if(a>=.8*wall){flag[i]=2;life[i]=1./perYear;continue;}
        Shape f=shape(a,c,geom);
        double m=margin(f);
        if(m<=0){flag[i]=2;life[i]=1./perYear;continue;}
        double h=log(.8*wall/a)/steps, mult=exp(h), t=0.;
        int k=1;
        flag[i]=0;
        for(int j=0;j<steps;++j){
            double u=a/rate(ds*f.deep),w=u*rate(ds*f.surface);
            double b=a*mult;
            Shape predictor=shape(b,c+h*w,geom);
            double U=b/rate(ds*predictor.deep), W=U*rate(ds*predictor.surface);
            double end=t+.5*h*(u+U)/perYear, C=c+.5*h*(w+W);
            f=shape(b,C,geom);
            double M=margin(f),stop=end;
            if(M<=0){stop=t+(end-t)*m/(m-M);flag[i]=1;}
            while(k<nt && times[k]<=end && times[k]<stop){
                double alpha=(times[k]-t)/(end-t);
                depth[i*nt+k]=a*exp(h*alpha);
                length[i*nt+k]=c+(C-c)*alpha;
                ++k;
            }
            t=stop;
            if(M<=0) break;
            a=b;c=C;m=M;
        }
        life[i]=t;
    }
}
