// Build against a built tree B: g++ <flags of B/build/src/apps/CMakeFiles/relion_lib.dir/flags.make> -I$B ref_transform.cpp
//   $B/build/lib/librelion_lib.a <libraries of refine_mpi.dir/link.txt> -fopenmp. Run: ref_transform map.mrc current_size threads [reps]
// Harness: Projector::computeFourierTransformMap, stock padded transform against the pruned one, same map, same process.
#include "src/projector.h"
#include "src/image.h"
#include <sys/time.h>
static double now(){timeval t;gettimeofday(&t,0);return t.tv_sec+1e-6*t.tv_usec;}
int main(int argc,char**argv){
  Image<RFLOAT> img; img.read(argv[1]);
  int cs=atoi(argv[2]); int th=atoi(argv[3]); int reps=argc>4?atoi(argv[4]):1; setBigArrayThreads(th);
  int box=XSIZE(img());
  Projector P0(box,TRILINEAR,2,10,2), P1(box,TRILINEAR,2,10,2); MultidimArray<RFLOAT> ps0, ps1;
  for(int r=0;r<reps;r++){
  { MultidimArray<RFLOAT> v=img(); setenv("TT_RELION_REF_PRUNED","0",1); double t=now(); P0.computeFourierTransformMap(v,ps0,cs,th,true); printf("stock  %.3f s\n",now()-t); }
  { MultidimArray<RFLOAT> v=img(); setenv("TT_RELION_REF_PRUNED","1",1); double t=now(); P1.computeFourierTransformMap(v,ps1,cs,th,true); printf("pruned %.3f s\n",now()-t); }
  }
  if(!P0.data.sameShape(P1.data)) { printf("SHAPE DIFFERS\n"); return 1; }
  double mx=0, md=0, s2=0, d2=0; long nz=0, neq=0;
  FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(P0.data){ Complex a=DIRECT_MULTIDIM_ELEM(P0.data,n), b=DIRECT_MULTIDIM_ELEM(P1.data,n);
    double m=sqrt(a.real*a.real+a.imag*a.imag), d=sqrt((a.real-b.real)*(a.real-b.real)+(a.imag-b.imag)*(a.imag-b.imag));
    if(m>mx)mx=m; if(d>md)md=d; s2+=m*m; d2+=d*d; if(m>0)nz++; if(a.real==b.real&&a.imag==b.imag)neq++; }
  double pm=0; FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(ps0){ double a=DIRECT_MULTIDIM_ELEM(ps0,n), b=DIRECT_MULTIDIM_ELEM(ps1,n); if(a!=0){double r=fabs(a-b)/fabs(a); if(r>pm)pm=r;} else if(b!=0) pm=1e9; }
  printf("box %d cs %d threads %d: data %ld elements, %ld nonzero, %ld bit-equal; max|stock| %.6e max|diff| %.3e (%.2e of max) rms rel %.2e; power spectrum max rel %.2e\n",
    box,cs,th,(long)MULTIDIM_SIZE(P0.data),nz,neq,mx,md,md/mx,sqrt(d2/s2),pm);
}
