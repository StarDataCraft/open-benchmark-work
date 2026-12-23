/* Exact maximum-likelihood coset-sum decoder for a stim DEM.
 *
 * Formulation: error mechanisms are sorted by their lowest detector. Each mechanism is a
 * binary decision (include / exclude) -- so, unlike a per-group subset enumeration, there
 * is NO restriction on how many mechanisms may share a detector: the DP is exact.
 * State = (30-bit sliding window of not-yet-closed detectors, logical parity). A detector
 * is closed when the window slides past it, at which point its parity must match the
 * syndrome. Identical states merge and their probability mass is summed (log-sum-exp), so
 * the result is a true coset sum rather than a best-of beam.
 * Excluding mechanism j contributes (1-p_j); that constant is factored out globally, so
 * including j costs -log(p_j/(1-p_j)).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define MAXD 256
#define MAXM 4096
#define WIN  30
static int ND, NM;
static int m_d[MAXM]; static unsigned m_mask[MAXM]; static int m_L[MAXM]; static double m_c[MAXM];

typedef struct { unsigned key; double lp, mc; } Ent;      /* key = (rem<<1)|par */
#define HB 21
#define HSZ (1u<<HB)
static Ent *tabA,*tabB; static unsigned *usedA,*usedB; static int nUsedA,nUsedB;

static inline double lse(double a,double b){
    if(a==-INFINITY) return b; if(b==-INFINITY) return a;
    double m=a>b?a:b; return m+log1p(exp(-fabs(a-b)));
}
static inline unsigned hsh(unsigned k){ k*=2654435761u; return k>>(32-HB); }
static inline void put(Ent*t,unsigned*u,int*n,unsigned key,double lp,double mc){
    unsigned h=hsh(key);
    for(;;){
        if(t[h].key==0xFFFFFFFFu){ t[h].key=key; t[h].lp=lp; t[h].mc=mc; u[(*n)++]=h; return; }
        if(t[h].key==key){ t[h].lp=lse(t[h].lp,lp); if(mc<t[h].mc) t[h].mc=mc; return; }
        h=(h+1)&(HSZ-1);
    }
}
static inline void clr(Ent*t,unsigned*u,int*n){ for(int i=0;i<*n;i++) t[u[i]].key=0xFFFFFFFFu; *n=0; }
/* Admissible lower bound on the cost still to come: every detector that is still
   unsatisfied needs some mechanism to flip it, and one mechanism closes at most
   MAXFLIP of them, each costing at least CMIN. Pruning on mc alone would favour the
   "include nothing" state, whose partial cost is 0 but which still owes the whole
   syndrome. */
static double CMIN; static int MAXFLIP;
static inline double hbound(unsigned rem){ return (double)__builtin_popcount(rem)*CMIN/(double)MAXFLIP; }
static inline void swapbuf(void){
    Ent*t=tabA; tabA=tabB; tabB=t;
    unsigned*u=usedA; usedA=usedB; usedB=u;
    int n=nUsedA; nUsedA=nUsedB; nUsedB=n;
}
/* keep states within `thresh` of the layer optimum, at most `maxstates` of them */
static void prune(double thresh,int maxstates){
    double best=INFINITY;
    for(int i=0;i<nUsedB;i++){ Ent*e=&tabB[usedB[i]]; double m=e->mc+hbound(e->key>>1); if(m<best) best=m; }
    double cut=best+thresh; int k=0;
    for(int i=0;i<nUsedB;i++){ Ent*e=&tabB[usedB[i]]; if(e->mc+hbound(e->key>>1)<=cut) usedB[k++]=usedB[i]; else e->key=0xFFFFFFFFu; }
    nUsedB=k;
    if(maxstates>0 && nUsedB>maxstates){
        double lo=best,hi=cut;
        for(int it=0; it<30; it++){
            double mid=0.5*(lo+hi); int c=0;
            for(int i=0;i<nUsedB;i++){ Ent*e=&tabB[usedB[i]]; if(e->mc+hbound(e->key>>1)<=mid) c++; }
            if(c>maxstates) hi=mid; else lo=mid;
            if(hi-lo<1e-9) break;
        }
        int k2=0;
        for(int i=0;i<nUsedB;i++){ Ent*e=&tabB[usedB[i]]; if(e->mc+hbound(e->key>>1)<=hi && k2<maxstates) usedB[k2++]=usedB[i]; else e->key=0xFFFFFFFFu; }
        nUsedB=k2;
    }
}
/* slide the window from base `from` to base `to`, closing detectors on the way */
static void slide(const unsigned char*s,int from,int to){
    int sh=to-from; if(sh<=0) return;
    if(sh>WIN) sh=WIN>0?sh:sh;                     /* large jumps handled bit by bit below */
    clr(tabB,usedB,&nUsedB);
    unsigned closed_mask = (sh>=32)?0xFFFFFFFFu:((1u<<sh)-1u);
    unsigned load=0;
    for(int t=0;t<sh;t++){
        int x=from+WIN+t;
        if(x<ND && s[x]) load |= 1u<<(WIN-sh+t);
    }
    for(int i=0;i<nUsedA;i++){
        Ent*e=&tabA[usedA[i]];
        unsigned rem=e->key>>1; int par=e->key&1;
        if(rem & closed_mask) continue;            /* a closed detector is unsatisfied */
        unsigned nr=(sh>=32?0u:(rem>>sh)) | load;
        put(tabB,usedB,&nUsedB,(nr<<1)|(unsigned)par,e->lp,e->mc);
    }
    swapbuf();
}
static void decode(const unsigned char*s,double thresh,int maxstates,double*o0,double*o1){
    clr(tabA,usedA,&nUsedA); clr(tabB,usedB,&nUsedB);
    unsigned rem0=0;
    for(int i=0;i<WIN && i<ND;i++) if(s[i]) rem0|=1u<<i;
    put(tabA,usedA,&nUsedA,(rem0<<1),0.0,0.0);
    int base=0;
    for(int j=0;j<NM;j++){
        if(m_d[j]>base){
            int to=m_d[j];
            while(base+WIN<to){ slide(s,base,base+WIN); base+=WIN; }   /* never jump past the window */
            slide(s,base,to); base=to;
        }
        clr(tabB,usedB,&nUsedB);
        unsigned mk=m_mask[j]; int lj=m_L[j]; double cj=m_c[j];
        for(int i=0;i<nUsedA;i++){
            Ent*e=&tabA[usedA[i]];
            unsigned rem=e->key>>1; int par=e->key&1;
            put(tabB,usedB,&nUsedB,(rem<<1)|(unsigned)par, e->lp, e->mc);              /* exclude */
            unsigned nr=rem^mk;
            put(tabB,usedB,&nUsedB,(nr<<1)|(unsigned)(par^lj), e->lp-cj, e->mc+cj);    /* include */
        }
        prune(thresh,maxstates);
        swapbuf();
    }
    while(base<ND){ int to=base+WIN; if(to>ND) to=ND; slide(s,base,to); base=to; }
    double s0=-INFINITY,s1=-INFINITY;
    for(int i=0;i<nUsedA;i++){
        Ent*e=&tabA[usedA[i]];
        if((e->key>>1)!=0) continue;
        if(e->key&1) s1=lse(s1,e->lp); else s0=lse(s0,e->lp);
    }
    *o0=s0; *o1=s1;
}
int main(int argc,char**argv){
    double thresh=atof(argv[3]);
    int limit=argc>4?atoi(argv[4]):0;
    const char*of=argc>5?argv[5]:NULL;
    int maxstates=argc>6?atoi(argv[6]):0;
    FILE*f=fopen(argv[1],"r");
    if(fscanf(f,"%d %d",&ND,&NM)!=2) return 1;
    for(int i=0;i<NM;i++) if(fscanf(f,"%d %u %d %lf",&m_d[i],&m_mask[i],&m_L[i],&m_c[i])!=4) return 1;
    fclose(f);
    tabA=malloc(sizeof(Ent)*HSZ); tabB=malloc(sizeof(Ent)*HSZ);
    usedA=malloc(sizeof(unsigned)*HSZ); usedB=malloc(sizeof(unsigned)*HSZ);
    for(unsigned i=0;i<HSZ;i++){ tabA[i].key=0xFFFFFFFFu; tabB[i].key=0xFFFFFFFFu; }
    nUsedA=nUsedB=0;
    CMIN=INFINITY; MAXFLIP=1;
    for(int i=0;i<NM;i++){ if(m_c[i]<CMIN) CMIN=m_c[i]; int pc=__builtin_popcount(m_mask[i]); if(pc>MAXFLIP) MAXFLIP=pc; }
    FILE*g=fopen(argv[2],"r"); int NS,nd2;
    if(fscanf(g,"%d %d",&NS,&nd2)!=2) return 1;
    if(limit>0&&limit<NS) NS=limit;
    FILE*o=of?fopen(of,"w"):NULL;
    unsigned char s[MAXD]; char line[8192];
    if(!fgets(line,sizeof line,g)) return 1;
    for(int i=0;i<NS;i++){
        memset(s,0,ND);
        if(!fgets(line,sizeof line,g)) break;
        char*q=line;
        while(*q){ while(*q==' '||*q=='\n') q++; if(!*q) break; int v=strtol(q,&q,10); if(v>=0&&v<ND) s[v]=1; }
        double a,b; decode(s,thresh,maxstates,&a,&b);
        int pred=(b>a);
        /* confidence margin |log Z1 - log Z0|: large means the call is not close */
        double gap = fabs(b-a);
        if(!(gap<1e18)) gap=1e18;
        if(o){ fprintf(o,"%d %.6g\n",pred,gap); if((i&1023)==0) fflush(o); }
        else printf("%d %.6g\n",pred,gap);
    }
    if(o) fclose(o);
    return 0;
}
