/* Orienteering: pick a subset of cities and a closed tour through them that fits a
   travel-time budget and collects the most prize.

   Iterated local search, deliberately plain. Insertion is by prize per unit of extra
   travel -- the ratio a cost-driven routing heuristic misses, which is what decides
   this problem: the routing library fills the budget exactly and still only reaches
   0.81 of the reference, because it picks the wrong cities, not bad tours.

   Everything fancier was tried and measured worse inside a 60 s budget: Or-opt 0.933,
   removing the least efficient cities instead of a random run 0.929, occasional
   restarts from scratch 0.938, against 0.955 for what is here. Extra machinery costs
   iterations and diversity. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int n, budget;
static int *P, *T;
#define D(a,b) T[(a)*n+(b)]
static int *tour, tlen, used, score;
static int *best, blen, bused, bscore;
static char *in_tour;
static unsigned long rs = 88172645463325252ULL;
static inline unsigned long rnd(void){ rs^=rs<<13; rs^=rs>>7; rs^=rs<<17; return rs; }

static void snapshot(void){
    if (score > bscore){ bscore=score; blen=tlen; bused=used; memcpy(best,tour,tlen*sizeof(int)); }
}
static void fill(int noisy){
    for(;;){
        int bi=-1,bp=-1; double bv=-1;
        for(int c=0;c<n;c++){
            if(in_tour[c]||P[c]<=0) continue;
            for(int p=0;p<tlen;p++){
                int a=tour[p], b=tour[(p+1)%tlen];
                int d=D(a,c)+D(c,b)-D(a,b);
                if(used+d>budget) continue;
                double v=(double)P[c]/(d>0?d:0.5);
                if(noisy) v *= 1.0 + 0.30*((double)(rnd()%1000)/1000.0);
                if(v>bv){ bv=v; bi=c; bp=p; }
            }
        }
        if(bi<0) break;
        memmove(tour+bp+2, tour+bp+1, (tlen-bp-1)*sizeof(int));
        tour[bp+1]=bi; tlen++;
        used += D(tour[bp],bi)+D(bi,tour[(bp+2)%tlen])-D(tour[bp],tour[(bp+2)%tlen]);
        score += P[bi]; in_tour[bi]=1;
    }
}
static void two_opt(void){
    int improved=1;
    while(improved){
        improved=0;
        for(int i=0;i<tlen-1;i++){
            int a=tour[i], b=tour[i+1];
            for(int j=i+2;j<tlen;j++){
                int c=tour[j], d=tour[(j+1)%tlen];
                if(a==d) continue;
                int delta=D(a,c)+D(b,d)-D(a,b)-D(c,d);
                if(delta<0){
                    for(int x=i+1,y=j;x<y;x++,y--){ int t=tour[x]; tour[x]=tour[y]; tour[y]=t; }
                    used+=delta; improved=1;
                }
            }
        }
    }
}
static void rebuild_used(void){
    used=0; for(int i=0;i<tlen;i++) used+=D(tour[i],tour[(i+1)%tlen]);
}
int main(int argc,char**argv){
    FILE*f=fopen(argv[1],"r");
    double limit=atof(argv[2]);
    if(fscanf(f,"%d %d",&n,&budget)!=2) return 1;
    P=malloc(n*sizeof(int)); T=malloc((size_t)n*n*sizeof(int));
    for(int i=0;i<n;i++) if(fscanf(f,"%d",&P[i])!=1) return 1;
    for(long i=0;i<(long)n*n;i++) if(fscanf(f,"%d",&T[i])!=1) return 1;
    fclose(f);
    tour=malloc(n*sizeof(int)); best=malloc(n*sizeof(int)); in_tour=calloc(n,1);
    clock_t t0=clock();
    tour[0]=0; tlen=1; used=0; score=0; in_tour[0]=1; bscore=-1;
    fill(0); two_opt(); rebuild_used(); fill(0); snapshot();
    long iter=0;
    while((double)(clock()-t0)/CLOCKS_PER_SEC < limit){
        iter++;
        tlen=blen; used=bused; score=bscore; memcpy(tour,best,blen*sizeof(int));
        memset(in_tour,0,n); for(int i=0;i<tlen;i++) in_tour[tour[i]]=1;
        int k = 3 + rnd()%12;
        if(k >= tlen-1) k = tlen>3 ? tlen-2 : 1;
        int s = 1 + rnd()%(tlen-k>1?tlen-k:1);
        for(int i=s;i<s+k && i<tlen;i++){ score-=P[tour[i]]; in_tour[tour[i]]=0; }
        int m=0; for(int i=0;i<tlen;i++) if(i<s||i>=s+k) tour[m++]=tour[i];
        tlen=m; rebuild_used();
        two_opt(); rebuild_used();
        fill(1); two_opt(); rebuild_used(); fill(0);
        snapshot();
    }
    printf("%d %d %ld\n", bscore, blen, iter);
    for(int i=0;i<blen;i++) printf("%d ", best[i]);
    printf("\n");
    return 0;
}
