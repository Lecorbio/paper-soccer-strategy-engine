// Relay | Paper soccer | C++20
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("O3","fast-math")
#endif
#include <algorithm>
#include <array>
#include <type_traits>
#include <bit>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>
#include <vector>
namespace relay{using U16=uint16_t;using U8=uint8_t;
using U32=uint32_t;
using U64=uint64_t;
using Bits=__uint128_t;
using Clock=std::chrono::steady_clock;
constexpr int N=117,EDGES=316,FEATURES=6301;
constexpr int dx[]={0,1,1,1,0,-1,-1,-1},dy[]={-1,-1,0,1,1,1,0,-1};
constexpr int jump[]={-9,-8,1,10,9,8,-1,-10};
constexpr Bits bit(int p){return Bits(1)<< p;}
constexpr int rotate(int p){return 116-p;}
constexpr int mirror(int p){return p + 8 - 2*(p%9);}
constexpr int goal(int p){return p<9 ? 0 : p>=108 ? 1 : -1;}
constexpr int vertex(int p){return p<9 ? 99+(p-3)*2 : p>=108 ? 100+(p-111)*2 : p-9;}
constexpr Bits north=Bits(7)<<3,south=Bits(7)<<111,nets=north|south;
constexpr Bits net(int s){return s ? south : north;}
inline int first(Bits b){return U64(b)? __builtin_ctzll(U64(b)): 64+__builtin_ctzll(U64(b>>64));}
inline int pop(Bits b){return __builtin_popcountll(U64(b))+__builtin_popcountll(U64(b>>64));}
struct Rng{U64 state;
unsigned operator()(){state ^=state>>12;state ^=state<<25;state ^=state>>27;
return unsigned((state*2685821657736338717ULL)>>32);}
unsigned below(unsigned n){return unsigned((U64((*this)())*n)>>32);}
float uniform(){return float((*this)()>>8)/16777216.0f;}};
struct Topology{U8 open[N]{},degree[256]{},index[256][8]{};
U16 id[N][8]{},transform[4][EDGES]{};
Bits lanes[8]{},marked=0;
U64 keys[EDGES]{};
Topology(){Rng rng{41251729};
int count=0;
auto link=[&](int p,int d){int q=p+jump[d];
if(open[p]>>d&1)return;
assert(count<EDGES);
open[p]|=1<<d;open[q]|=1<<(d^4);
lanes[d]|=bit(p);lanes[d^4]|=bit(q);
id[p][d]=id[q][d^4]=count;
U64 hi=rng();
keys[count++]=(hi<<32)|rng();};
constexpr int order[]={7,6,5,0,4,1,2,3};
for(int p=9;p<108;++p){int x=p%9,y=p/9;
for(int d:order){int u=x+dx[d],v=y+dy[d];
if(u<0||u>8||v<1||v>11)continue;
if((x==0||x==8)&&x==u)continue;
if((y==1||y==11)&&y==v&&x!=4&&u!=4)continue;
link(p,d);}
if((y==1||y==11)&&x>=3&&x<=5)
for(int u=3;u<=5;++u)if(std::abs(x-u)<=1&&(x!=u||x==4))
link(p,(y==1?8+u-x:4+x-u)%8);}
assert(count==EDGES);
for(int p=9;p<108;++p){if(open[p]!=255)marked|=bit(p);
for(int d=0;d<8;++d)if(open[p]>>d&1){int e=id[p][d],m=(-d)&7;
transform[0][e]=e;transform[1][e]=id[rotate(p)][d^4];
transform[2][e]=id[mirror(p)][m];transform[3][e]=id[rotate(mirror(p))][m^4];}}
for(int mask=0;mask<256;++mask)
for(int m=mask;m;m&=m-1)index[mask][degree[mask]++]=__builtin_ctz(m);}};
inline const Topology graph;
struct Board{Bits lanes[8],marked;
U64 key=0;
U8 open[N];
static constexpr U32 both=0x00010001;
U32 base[N]{};
int p=58,used=0;
U16 edges[EDGES]{};
Board():marked(graph.marked){std::memcpy(lanes,graph.lanes,sizeof lanes);
for(int j=0;j<N;++j)for(int t=0;t<2;++t)
base[j]|=U32(EDGES+vertex(t ? rotate(j): j)*57+(goal(j)<0 ? graph.degree[graph.open[j]]-1 : 0))<<(t*16);
std::memcpy(open,graph.open,sizeof open);}
bool bounce(int q)const{return open[q]!=255;}
void push(int d){assert(open[p]>>d&1);
int q=p+jump[d],e=graph.id[p][d];
edges[used++]=e;key^=graph.keys[e];
base[p]-=both;base[q]-=both;
open[p]^=1<<d;open[q]^=1<<(d^4);
lanes[d]^=bit(p);lanes[d^4]^=bit(q);
marked|=bit(p)|bit(q);p=q;}
void undo(int d,Bits za){int q=p;p-=jump[d];marked=za;
key^=graph.keys[edges[--used]];
base[p]+=both;base[q]+=both;
open[p]^=1<<d;open[q]^=1<<(d^4);
lanes[d]^=bit(p);lanes[d^4]^=bit(q);}
bool play(std::string_view moves){if(moves.empty())return false;
bool more=true;
for(char c:moves){int d=c-'0';
if(!more||unsigned(d)>=8||!(open[p]>>d&1)||goal(p)>=0)return false;
more=bounce(p+jump[d]);
push(d);
more=more&&open[p]&&goal(p)<0;}
return !more;}
Bits spread(Bits u)const{return((u&lanes[0])>>9)|((u&lanes[1])>>8)|((u&lanes[2])<<1)|((u&lanes[3])<<10)|
((u&lanes[4])<<9)|((u&lanes[5])<<8)|((u&lanes[6])>>1)|((u&lanes[7])>>10);}
int shot(int side,char* dirs)const{int prev[N],ig[N],head=0,tail=1;
Bits seen=bit(p);
ig[0]=p;
while(head<tail){int v=ig[head++];
for(int m=open[v];m;m&=m-1){int d=__builtin_ctz(m),q=v+jump[d];
if(seen&bit(q))continue;
if(goal(q)==side){int n=0;dirs[n++]=char('0'+d);
while(v!=p){d=prev[v];dirs[n++]=char('0'+d);v-=jump[d];}
std::reverse(dirs,dirs+n);
return n;}
if(goal(q)<0&&bounce(q)){seen|=bit(q);prev[q]=d;ig[tail++]=q;}}}
return 0;}
Bits layer(Bits wave,Bits& seen,Bits& next)const{Bits zk=wave;
next=0;
while(wave){Bits reach=spread(wave)&~seen;
seen|=reach;
next|=reach&~(marked|nets);
zk|=reach&(marked|nets);
wave=reach&marked&~nets;}
return zk;}
std::array<Bits,8> distances()const{std::array<Bits,8> zq{};
Bits wave=bit(p),seen=wave;
for(int d=0;wave&&d<7;++d)zq[d]=layer(wave,seen,wave);
zq[7]=((((Bits(1)<<99)-1)<<9)|nets)&~seen;
zq[7]|=wave;
return zq;}};}
namespace relay{constexpr int orient(int p,int t){if(t&2)p=mirror(p);
return(t&1)? rotate(p): p;}
inline int feature(int p,int d,int n,int t){return EDGES+vertex(orient(p,t))*57+(d==7 ? 56 : d*8+std::max(n-1,0));}
inline int degree(const Board& b,int p){return goal(p)<0 ? graph.degree[b.open[p]] : 0;}
inline float activate(float x){return x<0 ? 0.01f*x : x*x;}
inline float leaky(float x){return x<0 ? 0.01f*x : x;}}
namespace relay{constexpr float Win=4.0f;
constexpr float tick=0.005f;
constexpr float proof=3.0f;
inline float invert(float value){return value>proof ? tick-value : value<-proof ? -value-tick : -value;}
struct Parameters{float exploration=0.22f;
float unvisited=0.23f;
float visitWeight=0.11f;
int width=192;
int rootWidth=1500;
int work=0;};
struct Node{int first,count,visits;
float value;
int path;
U16 length:9;
U16 landing:7=0;
bool closed;
U8 truncated;
U16 sampled=0;
int16_t widen=0;
float mean=0;};
template<class Model>
struct Search{const Model& model;
Parameters par;
Rng rng;
std::vector<Node> tree;
std::vector<char> paths;
Clock::time_point deadline;
int leaves,expansions,steps;
bool stopped;
int stack[128],depth;
int start,cap,edgeLimit,beginEdge,player;
using Row=typename Model::Row;
Row accum;
char current[EDGES+1];
static constexpr int slots=8192;
U64 seen[slots]{};
U32 when[slots]{},serial=0;
bool complete,won;
int samples,skip;
explicit Search(const Model& netModel,U64 seed=434354353):model(netModel),rng{seed}{tree.reserve(1600512);
paths.reserve(12100000);}
bool check(){if(tree.size()>=1600000||paths.size()>=12000000||
(!par.work&&Clock::now()>=deadline))stopped=true;
return stopped;}
std::string action(int i)const{return std::string(paths.data()+tree[i].path,tree[i].length);}
static bool noDefence(const Board& b,Bits zk,Bits zi,int side){Bits ip=b.marked&~(zk|nets);
Bits wave=net(side^1),used=wave;
while(wave){Bits q=b.spread(wave)&~used;
zi&=~q;
if(!zi)return true;
wave=q&ip;
used|=wave;}
return false;}
static int escapes(Board& b,int s,int& qa,int count=0){if(--qa<0)return 4;
Bits za=b.marked;
int p=b.p,mask=b.open[p];
Bits land=b.spread(bit(p))&~(za|nets);
if(land){Bits wave=net(s^1),zm=wave;
while(wave){wave=b.spread(wave)&za&~zm;
zm|=wave;}
count+=pop(land&~b.spread(zm&~bit(p)));
if(count>3)return count;}
for(int m=mask;m;m&=m-1){int d=__builtin_ctz(m),q=p+jump[d];
if(!(za&bit(q))||graph.degree[b.open[q]]<=1)continue;
b.push(d);
count=escapes(b,s,qa,count);
b.undo(d,za);
if(count>3)return count;}
return count;}
static constexpr Bits corners=bit(9)|bit(17)|bit(99)|bit(107);
struct Hit{unsigned pos;float value;U64 key;Bits lanes[4];};
static constexpr int cacheSize=1<<16;
static constexpr bool useCache=requires(Model m){m.scale;};
std::unique_ptr<Hit[]> cache=useCache ? std::make_unique<Hit[]>(cacheSize): nullptr;
float evaluate(const Board& b,int side,Bits zb=0){if constexpr(!useCache)return uncached(b,side);
auto& e=cache[b.key&(cacheSize-1)];
unsigned pos=b.p+side*N;
if(e.key==b.key&&e.pos==pos&&!std::memcmp(b.lanes,e.lanes,sizeof e.lanes))return e.value;
std::memcpy(e.lanes,b.lanes,sizeof e.lanes);
e.key=b.key;e.pos=pos;
return e.value=uncached(b,side,zb);}
struct Shadow{U64 stamp=0;
Bits path;
std::array<Bits,8> bands;
typename Model::Row sum;
U16 row[N];}saved[N]{};
U64 batch=0;
template<int W> __attribute__((always_inline))
void gather(Row&r,const Board&b,int side,Bits zb,const std::array<Bits,8>&ds){auto& a=saved[b.p];
bool hit=batch&&a.stamp==batch;
auto z=hit?a.sum:Row{};
if(hit){for(int d=0;d<8;++d){Bits m=ds[d];
m&=~a.bands[d]|zb|a.path;
for(int h=0;h<2;++h)for(U64 k=U64(m>>(h*64));k;k&=k-1){int p=__builtin_ctzll(k)+64*h;
int row=d==7?feature(p,7,0,side):U16(b.base[p]>>(16*side))+d*8;
if(row==a.row[p])continue;
auto& w=model.w[row];
auto& old=model.w[a.row[p]];
z.template combine<W>(w,&old);}}}else{for(int d=0;d<8;++d){Bits m=ds[d];
for(int h=0;h<2;++h)for(U64 k=U64(m>>(h*64));k;k&=k-1){int p=__builtin_ctzll(k)+64*h;
int row=d==7?feature(p,7,0,side):U16(b.base[p]>>(16*side))+d*8;
z.template combine<W>(model.w[row]);
a.row[p]=row;}}}
if(!hit){a.sum=z;a.stamp=batch;a.bands=ds;a.path=zb;}
r.template combine<W>(z);}
#ifdef __x86_64__
__attribute__((target("avx2")))void simd(Row&r,const Board&b,int side,Bits zb,const std::array<Bits,8>&ds,float*h){gather<32>(r,b,side,zb,ds);
model.template hidden<32>(r,h);}
#endif
float uncached(const Board& b,int side,Bits zb=0){Bits wave=bit(b.p),zn=wave;
std::array<Bits,8> ds{};
ds[0]=b.layer(wave,zn,wave);
if(ds[0]&net(side))return Win;
Bits zi=wave&~corners;
if(!zi)return -Win;
ds[1]=b.layer(wave,zn,wave);
if((ds[1]|ds[0])&net(side^1)){bool qi;
if(!region)qi=noDefence(b,ds[0],zi,side);
else{Bits iq=(ds[0]&net(side^1))?b.spread((region&~ds[0])|net(side^1)):attack;
qi=!(zi&~iq);}
if(qi)return -Win+tick;}
float penalty=0;
if((ds[0]&net(side^1))&&pop(ds[0]&~nets)<=10){Board io=b;
int qa=16;
int n=escapes(io,side,qa);
if(!n)return -Win+tick;
if(n<=3)penalty=.14f*1.5f/(.5f+n);}
for(int d=2;wave&&d<7;++d)ds[d]=b.layer(wave,zn,wave);
ds[7]=(((((Bits(1)<<99)-1)<<9)|nets)&~zn)|wave;
auto r=accum;
model.addEdges(r,b,side,beginEdge);
float v;
if constexpr(useCache){
#ifdef __x86_64__
if(__builtin_cpu_supports("avx2")){float h[32];
simd(r,b,side,zb,ds,h);
v=model.finish(h);}else
#endif
{gather<16>(r,b,side,zb,ds);
v=model.predict(r);}}else v=model.value(r,b,side,ds);
return v-(1.f-v*v)*penalty;}
void add(int n,float value){bool solved=std::abs(value)>proof;
if(value<-proof)won=true;
tree.push_back(Node{0,0,0,value,int(paths.size()),U16(n),0,solved,false});
paths.insert(paths.end(),current,current+n);}
Bits danger=0,attack=0,region=0;
static Bits reach(const Board& b,Bits qg){Bits seen=qg;
while(qg){qg=b.spread(qg)&b.marked&~seen;
seen|=qg;}
return seen;}
void masks(const Board& b,int s){Bits foe=reach(b,net(s^1));
if(foe&bit(b.p))foe&=~reach(b,bit(b.p));
danger=b.spread(foe);
region=reach(b,net(s));
if(region&bit(b.p))region=0;
attack=b.spread(region);}
bool duplicate(U64 key){int i=int(key)&(slots-1);
if(when[i]==serial&&seen[i]==key)return true;
when[i]=serial;seen[i]=key;
return false;}
void enumerate(Board& b,int n,Bits zb=0){zb|=bit(b.p);
int p=b.p,mask=b.open[p],cnt=graph.degree[mask];
int qh=cnt>1 ? rng.below(cnt): 0;
Bits za=b.marked;
for(int j=0;j<cnt;++j){if(++steps>edgeLimit||((steps&255)==0&&check())){complete=false;return;}
int d=graph.index[mask][qh];
if(++qh==cnt)qh=0;
int q=p+jump[d];
current[n]=char('0'+d);
if(goal(q)>=0||graph.degree[b.open[q]]==1){if(goal(q)==player){add(n+1,-Win);return;}
float loss=Win+(goal(q)>=0?2*tick:tick);
if(int(tree.size())==start||(int(tree.size())==start+1&&tree[start].value>loss)){if(int(tree.size())>start){tree.resize(start);}
add(n+1,loss);}
continue;}
bool rebound=b.bounce(q);
bool zs=!rebound&&(danger&bit(q));
if(!zs)b.push(d);
if(n<2||!duplicate(zs?(b.key^graph.keys[graph.id[p][d]]):b.key)){if(rebound)enumerate(b,n+1,zb);
else if(++samples>skip){++leaves;
float value=zs?Win:evaluate(b,player^1,zb);
if(int(tree.size())==start+1&&tree[start].value>Win){tree.resize(start);}
if(value<proof||int(tree.size())==start){add(n+1,value);
tree.back().landing=U16(q);}
if(int(tree.size())-start>=cap||samples>=cap*5||
((leaves&63)==0&&check()))complete=false;}}
if(!zs)b.undo(d,za);
if(!complete||won)return;}}
void expand(Board& b,int s,int i){if(!++serial){std::memset(when,0,sizeof when);++serial;}
++expansions;++batch;
start=int(tree.size());samples=0;
cap=i==0 ? par.rootWidth : par.width;
int qr=cap;
if(i)cap=tree[i].widen?std::abs(tree[i].widen):std::min(cap,32);
skip=0;
if(tree[i].count>0){skip=tree[i].sampled;
int first=tree[i].first,n=tree[i].count;
for(int j=first;j<first+n;++j){const auto copy=tree[j];tree.push_back(copy);}}
auto za=rng;
rng.state=b.key|1;
edgeLimit=steps+std::max(1000,cap*24);
beginEdge=b.used;player=s;complete=true;won=false;
accum={};
model.addEdges(accum,b,s^1);
size_t oldPaths=paths.size();
masks(b,s);
enumerate(b,0);
rng=za;
if(stopped&&i!=0){tree.resize(start);paths.resize(oldPaths);return;}
Node& a=tree[i];
a.first=start;a.count=int(tree.size())-start;
a.truncated=complete?0:(a.truncated?a.truncated:
std::clamp(int(128+126*a.value),1,254));
a.sampled=samples;
a.widen=a.truncated&&cap<qr?std::min(qr,cap*3):0;
if(!a.count){a.closed=true;a.value=complete?-Win:-1.01f;}}
int select(const Node& n)const{int best=-1;
float qb=-1e9f;
float factor=(depth==1?1.16f:1.f)*par.exploration*std::sqrt(std::log(float(n.visits+1)));
bool zk=n.count>=12&&n.visits>1;
int zr[N];
if(zk){std::memset(zr,0,sizeof zr);
for(int k=n.first;k<n.first+n.count;++k)zr[tree[k].landing]+=tree[k].visits;}
for(int k=n.first;k<n.first+n.count;++k){const Node& c=tree[k];
if(c.closed)continue;
float v=-c.value+(c.visits ? factor/std::sqrt(float(c.visits)):(std::clamp(par.unvisited+.19f*(c.value+n.value),.06f,.56f)));
if(c.visits)v+=0.56f*(c.value-c.mean);
if(zk){int qm=std::min(200,zr[c.landing]-c.visits);
if(!c.visits&&!qm)v+=0.09f;
if(qm)v-=0.21f*qm/(4.f+qm)/(1+c.visits);}
if(v>qb){qb=v;best=k;}}
return best;}
void backup(Node& a){++a.visits;
if(!a.count)return;
float best=-10;
bool closed=true;
for(int k=a.first;k<a.first+a.count;++k){const Node& child=tree[k];
best=std::max(best,invert(child.value));
closed&=child.closed;}
if(closed&&a.widen)a.widen=-par.width;
a.closed=(closed&&!a.widen)||best>proof;
a.value=a.truncated&&best<-proof ? -1.01f : best;
if(a.truncated&&depth&&best<proof){float qc=(int(a.truncated)-128)/126.f;
a.value+=(a.widen?.53f:.37f)*std::max(0.f,qc-a.value);}
a.mean+=(a.value-a.mean)/a.visits;}
void iteration(const Board& root,int s){Board b=root;
int i=0;
depth=0;
while(tree[i].count){const auto& at=tree[i];
if(at.widen<0||(at.widen>0&&(at.value<-1.f||
at.visits*96>=at.widen)))break;
stack[depth++]=i;
i=select(tree[i]);
assert(i>=0);
const Node& c=tree[i];
for(int j=c.path;j<c.path+c.length;++j)b.push(paths[j]-'0');
s^=1;}
stack[depth++]=i;
expand(b,s,i);
if(stopped&&i!=0)return;
while(depth>0)backup(tree[stack[--depth]]);}
int choose()const{int best=0;
float qb=-1e9f;
const Node& a=tree[0];
for(int k=a.first;k<a.first+a.count;++k){const Node& c=tree[k];
float v=-c.value;
if(v>proof)v+=100;
else if(v<-proof)v-=100;
else v+=par.visitWeight*std::log(1.0f+c.visits)+(c.visits?0.42f*(c.value-c.mean):0.f);
if(v>qb){qb=v;best=k;}}
return best;}
int held=0,who=-1;
Board previous;
int findReply(const Board& b,int side){if(!held||held>=int(tree.size())||who!=side||tree.size()>850000||paths.size()>5800000)return 0;
const auto& a=tree[held];
for(int j=a.first;j<a.first+a.count;++j){const auto& c=tree[j];
if(!c.count||c.closed||b.used!=previous.used+c.length)continue;
Board x=previous;
for(int p=c.path;p<c.path+c.length;++p)x.push(paths[p]-'0');
if(x.p==b.p&&x.key==b.key&&!std::memcmp(x.lanes,b.lanes,sizeof x.lanes))return j;}
return 0;}
std::string play(const Board& b,int side,int ms){deadline=Clock::now()+std::chrono::milliseconds(ms);
leaves=steps=expansions=0;stopped=false;
int qc=findReply(b,side);
held=0;
if(qc){tree[0]=tree[qc];
if(tree[0].truncated)tree[0].widen=-par.rootWidth;}else{tree.clear();paths.clear();
tree.push_back({});}
int n=b.shot(side,current);
if(n){if(qc){tree.resize(1);paths.clear();}
add(n,-Win);tree[0]={1,1,1,Win,0,0,0,true,false};
return action(1);}
do{iteration(b,side);}while(!tree[0].closed&&!stopped&&(par.work ? leaves<par.work : !check()));
if(tree[0].count){held=choose();who=side;previous=b;
auto move=action(held);
previous.play(move);
return move;}
Board f=b;
std::string move;
while(f.open[f.p]){int d=__builtin_ctz(f.open[f.p]);
bool same=f.bounce(f.p+jump[d]);
f.push(d);move+=char('0'+d);
if(!same||goal(f.p)>=0)break;}
return move;}};}
namespace relay{template<int H,int K>
struct Packed{struct alignas(16)Row{int16_t v[2*H];
template<int W=16> __attribute__((always_inline))
void combine(const Row& r,const Row* prev=nullptr){using V16=U16 __attribute__((vector_size(16)));
using V32=U16 __attribute__((vector_size(32)));
using Vec=std::conditional_t<W==16,V16,V32>;
static_assert(sizeof(Vec)==W&&4*H%W==0);
for(int i=0;i<2*H;i+=W/2){Vec a,b,c;
std::memcpy(&a,v+i,W);
std::memcpy(&b,r.v+i,W);
if(prev){std::memcpy(&c,prev->v+i,W);b-=c;}
a+=b;
std::memcpy(v+i,&a,W);}}
void add(const Row& r){combine<16>(r);}};
Row w[FEATURES];
float scale,u[H][K],z[K],fold[H][K];
void load(std::string_view ix,float step,float je){scale=step;
std::vector<U8> ze;
auto iv=[](unsigned char c){return c-33-(c>34)-(c>63)-(c>92);};
unsigned word=0,bits=0;
for(size_t i=0;i<ix.size();i+=2){word|=unsigned(91*iv(ix[i])+iv(ix[i+1]))<<bits;
bits+=13;
while(bits>=8){ze.push_back(U8(word));word>>=8;bits-=8;}}
size_t zk=146+ze[40]*8,lo=zk+H;
size_t pos=lo+H*K+K;
auto get16=[&](){int x=ze[pos]+256*ze[pos+1];pos+=2;return x;};
int freq[8][256]{},cum[8][256];
U8 lut[8][4096];
for(int k=0;k<8;++k){int ji=ze[pos++],jc=256-ze[pos++],end=0;
for(int i=0;i<256;++i){if(i>=ji&&i<jc)continue;
int f=ze[pos++];
if(f==255)f=get16();
freq[k][i]=f;cum[k][i]=end;
for(int j=0;j<f;++j)lut[k][end++]=i;}
assert(end==4096);}
U32 state=get16();
state|=U32(get16())<<16;
auto next=[&](int k){int slot=state&4095;
int s=lut[k][slot];
state=freq[k][s]*(state>>12)+slot-cum[k][s];
while(state<(1u<<23))state=(state<<8)|ze[pos++];
return int8_t(s);};
int8_t ik[H*(H+7)/2];
for(auto& c:ik)c=next(2);
for(int i=0;i<FEATURES;++i){int j0=i<316?i:(i-316)%57;
int mask=i<316 ? 0 : 146+8*ze[41+(i-316)/57];
if(!(ze[mask+j0/8]>>(j0%8)&1)){w[i]={};continue;}
int p=(i-316)/57;
int lag[]={i-8,i-57,i-513,i-(2*(p%9)-8)*57};
int k=0,ja=next(5);
for(int j=0;j<H;++j){int meta=ze[zk+j],qz=std::clamp(ja+(meta>>3)-4,0,9);
int zo=32<<qz;
for(int f:lag){int c=ik[k++];
if(f>=316&&f<i)zo+=c*w[f].v[j];}
for(int h=0;h<j;++h)zo+=ik[k++]*w[i].v[h];
int delta=next(std::min(7,qz+(meta&7)));
if(delta==-128){int low=U8(next(0));
delta=low+256*int(next(0));}
w[i].v[j]=(delta+(zo>>(6+qz)))*(1<<qz);}}
auto ie=[&](){return je*int16_t(256*next(3)+int8_t(ze[lo++]));};
for(auto& row:u)for(float& x:row)x=ie();
for(float& x:z)x=ie();
assert(state==(1u<<23));
for(int j=0;j<H;++j)for(int k=0;k<K/2;++k){fold[j][k]=.5f*(u[j][k]+u[j][k+K/2]);
fold[j][k+K/2]=.5f*(u[j][k]-u[j][k+K/2]);}
for(int i=0;i<EDGES;++i)
std::copy_n(w[graph.transform[2][i]].v,H,w[i].v+H);
for(int p=0;p<N;++p)if((goal(p)<0)||(bit(p)&nets))
for(int i=0;i<57;++i){int dest=EDGES+vertex(p)*57+i,src=EDGES+vertex(mirror(p))*57+i;
std::copy_n(w[src].v,H,w[dest].v+H);}}
void addEdges(Row& r,const Board& b,int t,int firstEdge=0)const{for(int i=firstEdge;i<b.used;++i)r.add(w[graph.transform[t][b.edges[i]]]);}
template<int W=16> __attribute__((always_inline))
void hidden(const Row&r,float*a)const{using V16=float __attribute__((vector_size(16)));
using V32=float __attribute__((vector_size(32)));
using V=std::conditional_t<W==16,V16,V32>;
static_assert(sizeof(V)==W&&K%16==0);
constexpr int L=W/4;
V q[K/L]{};
float s[H],d[H];
for(int j=0;j<H;++j){float x=activate(scale*r.v[j]),y=activate(scale*r.v[j+H]);
s[j]=x+y;
d[j]=x-y;}
for(int j=0;j<H;++j)for(int k=0;k<K/L;++k){V x;
std::memcpy(&x,fold[j]+L*k,W);
q[k]+=x*(k<K/L/2?s[j]:d[j]);}
std::memcpy(a,q,sizeof q);}
float finish(const float*a)const{const int O=K/2;
const float*b=a+O;
float y=0;
for(int k=0;k<O;++k)y+=(leaky(a[k]+b[k])+leaky(a[k]-b[k]))*z[k];
return std::tanh(.5f*y);}
float predict(const Row& r)const{float h[K];
hidden<16>(r,h);
return finish(h);}
float value(Row r,const Board& b,int t,const std::array<Bits,8>& ds)const{for(int d=0;d<8;++d)for(Bits m=ds[d];m;m&=m-1){int p=first(m);
r.add(w[feature(p,d,degree(b,p),t)]);}
return predict(r);}};}
namespace relay {
using Model=Packed<40,32>;
void init(Model& model,Parameters& par){
model.load(
std::string(
"gPwj}x~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#|Z~#dcXL!:$o-;!2'_P/'}S#8z.!8tPe:!.!(!S#!C-|xf$M9~Pi#HS#QA)'(!!e9y[x(BMB#P$oxj#X1R-w#JM8#@(Dxd$~'_.!'=R~:!$r'eS#8XsJ'~*O!C&7Dw!d&8Di!!!%!:!d'_P3#H!&)%[O#i0-!$@T]3)H[P$o8Y!d'_P3)%[O#i0-8z)%`!A!`#3B)%[O#i0-((4<]3)H_>&WYAA!`#8|#I=1`#A!]4!d^YA!`#>Y!D@=`#A!0=!:_`A!`#)PP+@o`#A!1!8U_xA!`##s[=@{`#A!Si>/_~A!`#n`_)@~`#A!HQ_kA#`#)/-N-9!C$o8Y!d'_P3#H-=gk$n8Y!d'_P3#H-=!C$o8Y!d'_P3#H-A].lLyX3z]F*{l*2o!JG/jJKA^pnPKp;mW9*jOr{~`hG<c)SBQOq(Xmrh+8sDZZV+1/uW:$qVR%^C<8|hZ9p<,zT0-@.3U7q)*N<$!obDoB5z$zMo='ExVTZKD)rE86A-^.eCox{m@mYBM56/[#+{}w#5=p<(d&,~{r_eTy%X0fAE[!:9daye_:L=8B=6^'sZ9*uY't>0N.l,}RnaC9QkOSfHVxR)K,/<H/zs5OnSE/6{BSBh]_ZGD%x03EPb)!>})J*S:%VkLljJyAyP&sOvb'(kcO+&uVU$RTu52UB4x9-ZH7/f6*S3H4iFerJ/=Kr`*<ENA}V9IO>u}W]0e1A2OBZ#H(<G6*H,9{D![QrQ&QaGzAp{a7WZp-GW<<e5av9M'+Gc(#ecy|!SV<xo%g-kWXQ7IyfHbE1@[cC$aF7bOC[5g-/E13cRKcg7LJ(boC0Wg{0e`C75/}T4z*(X0#8doiPuLTH{]1yDe9$}`83%@{k67P1k@XbstE.YrgaD<d0wm-vswd,TtxPz>!a'C,y*CL[ec7zOQyHfzCqV{sLu^hI#d!lLK.l7&c0zPiLVwGZ~E8nJQBN&1Rj`vPwTv/GYQ}|!aC$&FFG}sk;yDnGlwo7OCr[F|5M|(H^L'wDhgur(mWafMFx,yqZ4-z@x|2Frr%5KG7j/#rf:O.L|aa,VSfNdxapV`JFgiq<cygf<xE1#cR%z=>(*5;(2_:B_EF*D+Cf0x3gS6DiJHkWZW!EC8*(2YfcZh<&_4)!,`/#9'~6&b4xbziz~{Gou.vlp[HBxl+%FUT.$I:VmB<uw`4$KKKo3y<B|+;bN>Ddx<X&X$q[*[C/9m]A~ow#m<Jwh6pg%rfS-M+lh4lo)QyWF<wD3aj(s>N!;f_@&{F8sEm(>f~o;96H,S9FYWzb.ykmNLxl'2`uFPIkqcH<{0~%qDULwOZRi8:I;&~:L;:FrECa6Sd4'jLw.;P}wpI02-XGNb@I}aX3hZH!z=)Z&&}8.)AU82{ZF_5j3@2d{dj<%>P[(E_bM!pcR1o9xA|C7$c/r(247Umw=wy)5#nO-qIx#Am2#b<0x%VS%e}kTC<Nixv'E0a^6)((f:l:5DPjVYp)+nOFxm>gl_|!6<4R45C1^L9g$g_8_`6iX>XCq_F_O!{wVRAd!8'ms)Wun3Ah4xCc2QxWc#et*l}$Q5.!q/J6d2Hv,47V/nfb!/N0nj*/:TRe,/(hrd}/W8UX/$ovP%_9tJJxf_0X7t=D2oit[**BCl,UCm['>q,VOIz,7R5S&1j59%_|a:/i7k.CiZHOYRu99!zhAX:a3M}o{>*N)_!8O;=)$+K[B}4{!&Ytrlqui3<6r:OnL0($7#w_631/HD{]^O.|ZdG<3]NXQnBbJm0H&1R:8I6LE'=oJe:Io6ZAM8}o17U+zOCt`CG{/j`R:nV}14V[T&d,d+I8lR}1Y8P%b)F.cKnGAq7AYK|2HJ>qwH4)Ot9i5[hEvI+<]xB=L5cp23[e^['%-/R%PqqCbpkf/D&:ZL['5%`q6dgS8d>ZmBmISs@P;<k>|$v-~8N*kS0eZLV#3NKJj]2FXD3pJS;%BU$1^O_H}!qSZzEjx5YmaJ*!7!!!!!!!!!!!!!!!!!!O`nU5HMkvTi4Y+HE7U"
"E>k.72>`Su4EE8%S8[!d'_><!t'_P7#'-<gk#H-=!C$o8^!d'_P3#H'a!C$o-=!C$p8Y!d']P3!!-=!C$o8Y!!'_!!!!-=!!$n8Q!d!!!!#H!!!!$n!*!!!$!!!!-9!C$n!!!!'_P##HP'!!!!8Q!d'_!!#H!!!C$n8Y!!'_!C#H-=!C$o8Q!d'_P##H-=!C!#8Y!d']!2#I-=!C$oP+#H'aP3$n-B!d'_P3#H'aPD$n8Y!d*Mgc$,2z!d&8Dy#i->PT&7Du#70,E0%tGd9g0n>`&yZ'Qv71Y:Y!'zjyE66wxH0'{6:Z}@'`ymSsJD@Amu<_8[3HRp5k8~%22|8z%S8YPT&78Y!d'_P3#H-;!C#I8U!C!#8Q!!'aP##H!!!!!!!!!!!!P3!!!!!!!!8Q!d!!!!!!!!!!!!!!!!!$!2!!!!!!!!8Y!!!!!!!!!!!!!!!!!!']!!!!-9!!!!!!!d!&!2#I-9!C$o8Y!!']P3$n8Y!C'^8Y!!-=PD$n8Y!d'_P3#H-@PD'^P3#H0,!S&8[K#X5j99(C%*j1F:(n_=&kKIpw}|9~F1y9s^|[4D}a%|}y!jZFdmjdF9(DGd9F&7Ds!d'_P3#H$r8b#H!$P##H!*!!!!!*!!!&!!!!-9!C$o!!!!!!P##H8U!d'_!2$o>6Q(*N8z'<p.;'JOQSjx}k-I}a%qgJ#-EK}r%z[6!tgQg`$m!$,M5rPP#i*OP3!!']!2!!!!!!$n!!!!']!C#H-B!d-=8r&yxUSdQV^AWPGVgZNYxJ:)4=sFT6{;xV]aET!t$n!*!!$n!*!!!!PD$ngc&6b8O~$T>:Op0sgN!tfY1s#X-=#H%err'[{BLG.`[8PD#HgN'Z03:bN8r!bULAe|ne'JR;GOYR$c.oZ0Nw$)Hw9j!i&`xrBuq`ANM0__L(cUfZ'hOl`PO83#NQwfFWjG0A)xuK$*3Qf[^r%3p3&b}0GB2,D4R<fO-(==B~=)c_*n8^+Fqw`fE_@!aQj3g9nFOZp/xY[~#^i:&VTh!:PAKzVxIqxg2TH3<MPo6H8d1[5[=-Ns#09:z]$d2,CKI*oRT26_>53&8O*z0HB!,Pe|i[1]_@5DK:Eon5so5,4n:Er]p3)IGpdT8XMNww0,JWTQ4o[x1_$vl_9Q{5^B;Z3N3I.i&g<pg+AjJXP7^Pp%juZMAr+&(xF-J%$L1:&/SnMQw6=nK7v~y,M=`.Vz^1l+%S}6M@X[K!yf{^CGirs_d5rp5rU5Yi}S^VFtS&_DH_A>JI7C^~UK[!nKzZk4f(Inq<n-s03~1c'|KFnkJ(QAf%$Hp1Ojnd2s:G;p_%vtsHzdn$s:=:!QQZ1e=b3E0z[B4j4q[<9YV*7$mRf|>.:KH(_EX`3,=#4M:}[BHScV*D:z8q8ba|@ME(yUsD.;)-%Sw5X^P)ngdGg+.s*4OQ9zhN>O9;*7'^M:aZu83Kb=;}e_F`E7i:J+'hU:/QI2=D+4`bWUx-JHqN>'+;ff$mdFc,UX=:_UTiCLF<6C>`&<ut-K55)g';d[]m,}5Te:pk]!/Q2#5$;ZLz@mq(s50oJ2AsX],g}@O~x|s;PL<RFe4R%upaCTUUPEoa4jT$-/yHS6Zin(5O<=}UklEl-6R50Kw_a0aw[{9|/T=;c%/0Vg=4mCBx|E_nJ|w}07pPPnP@i.K3,-nS/;$rdp}rHW7|5$q*#8C2V0U.P^z--ZjyK{_0NCzJo9b|n>0N}J__Gyh5S>x;..f]Vel&F9%9#%$_3VMLDNp]8lU!(B3dRJw+iSptS0B`m;#3t+3>}X4%KlJRcAFN1%2bwW.9rlz2J-iiR5T9c#4i;q2s=~REe<^53)%lA]lPp[B@]mBI%{kGIj7n=(OZn@EESVgM-R,6}ML9tn9H#A]*I%i7MwE[f`C3!JZ:z|R%Sd(OkRkX=cu]_io>J@_i6c@A56j)<kkgF9je6Uk/u0],op3J<0{z()X-c>5W|(0|$SQ_%MY;18_]dv#.%re<wZ:nu3/Ok25~i+=Gc'RtUj;/-Lbd,</F6mccmKAz/7P;4g,b<6EjDWoX1W)B"
":a6WhL`88kxOes;<fg!Y_msmET01RPVfh@^7-Rzj9g*4$I<m-h)6UB+R=98<S;./TpP/U9E1)8ClGa=t@f)>.`HI#]ZL<#Z+m=2oz3|&y}$rmSL9%eE$>*HAzZ=.DKPmR*1h`4GhE84=Ye|d8WG&SZDy0Z%c'^||rk&l%9!Rxo!}L7>0nAE@_qz&-'7PV$GT(^;rfaXGBEp/=S(LI{vTD$'Am>6>IV<{^a5-8vRf'J`h(qv$Dm@h+H_N[Uw2`[L`wRLjN#9P.JZ@aCP,MWQq|Jm]S*lmW6DfCza}K3z/w-YuPd+7#@c&J!Ghty5dWf1@GVj8,i%>}lw-;/HPfzj660l_My4=S^3t`CN.mDO[O~`RF@u6Ezs`A#s;z=o#%^(XgOivFr=/Oi=8%ILkN:_XA`FZ9bMr)+>pfANviia>go]fJS}WTP30f#y[+C8&9H@)F0dt-l[4bk3xitN)hyKI_e1A{ROK|Ns]@W.4q9ncp-TSzt^8LI7J=o.Q:elvFWn5Rt9s!`#I])DO!@8K4Om~W2qFvozGb{^($8h.8ME{6T27tlbb*T|VLo<:ch<9JzH|>D5]8>gYPGW=g(jg}|in%_7PEn<l&6!Bqo&n9ouc-%zK92ca;W!4+D<9fJkso^h*7Bhbn5FX}_54rz2dzTmTklIjifu3EQ0aSW55Sag=or4}F53|4J09^{r|z}l:bl>;l9@kt@2z{Kvv7DyZ/l@GQD16$WsWi]BC51Z-vZ#]*sRl=qHDeU^O`}x}96zB-8>T/@J97M)t+@hAu%6`5!-|tsMB@IiYOe-bao#MKQi=TZX<,VCXoO5iLt#kML-NSJ_n=]b{8!Kxrdt[G97t&#*Z,U5-bjcU%fQw9$NMVG{Tpd,#oFbk*D2me#},k!sc<jhHS-[PJi9>4G'HwGjbmx#<r{h8ydl<^&Xg5Fg/Hs7S[)kKYyAEFq>1cZp|iOh-_ZULs^oCZXM^}p=Dgqa5G)%v%W+fv3D9Xhu[pWeMcKaUa8a|s=4eRE&e(9'fgEPJgDWe]+rL/@5PUpSfEwrKn/4&oZaGsFTn&R$*KT:u4_iJ^{hcTi@(,H#qom7oXc*Xs}_1<F#n_Q[V,Qz:l+e]tmYBej#$ODUH|/QBdT@0E[w,;dFL#iQtUIVXfi!,we8Hsg{&TXI]]Y}%nJY*oPHb,['KR3JS,<h3@IY2[3,F_5N6U|PhaNjBR0C/]*rB3cZ0m(Sb_eAtEB,flP(BM3+Eqk_7WCOiA3(2krd%tZ,s'.PfY;hWa/p+5$16f8+B5WoPa*FyA@W`Uz*QW`.{sM!.qyey)HVU%ZWK=ir`[u.a'N]7Oc+3=yf@yS^{,|8wu/B%n[luBQrT>6nh+qM$4hK[0ItO:A8ke2m'T@dQ5|dS0&shBK+5`wyqksh2i2eqM0h/i29i5@':W*IaFF%6ay;x1!XAger0G^+M:{A11B}9@a4S%|&#3bhql%GO^YgSY=7WTaZs|Jl;|/S~$lDg&(Xq~#L(!xN<>NN3cP4aZ{#TyZtW[w8-=d!F`As#=vb.,~X|<@WYf2Q3f'UG&a6kaQAK%opVf:b/OO`'Tx|o4W_8!`*Vc'Ua!{Ic{h@de*GZh>pKk($]eMudd!d13_KW$:cs&@S0M7V([3kqY/JRvHt`@FDrc$bgK0m`>k^)u!J+a!lQft%W9Y;$-sv_.w,+hauni[^%J@;k'yn(t8CUSi{.MV|Z&)Wrg5vZw*u<Mm!rfyrIP70djWVCKLaZTyx{4HBDh`'lgrcYs2|):iwa+^+*4_p9*L'G6,thN2BwEB$OJ.%@[/7tu+Y3E<6.Se)PLs_sD|jfS8ExjpwV|;do#iQk|~TC0hHS0GjquPx/h8FTkqZ+T[(u<H*$^koRe&o5LqqwY(0vmAL()KpCQIHMr>/Oh}Vq7><GYmjF<_CbWC2A>8>3(3aH^+V-CrfI|ggj]cm6U'ebw~}T,U!;v)P]$2iP4yb'-Asq'/#'s@=i,cb/&)R@6Bw4=`,9b1(u'4Im|Jh*hD9gCuh/7u7D:DTC:6]DZ's;!3bh'(=WKX`~Nyd>`T':mjDQ"
"eGjqb-E8L+62&4O@l%qco:38wW{{xa)vs&'hBzT1Z{xq-9s]RZrTAzt]^M6~}=4Ms&kS{RS9umb`|a&;G;R+{$aqyf{LatmlCItIn*-r8z.$yf+{3(KB9K2hZk!`IrilL(f4oH6$bJ}9x4j@D_(CnGox:'Uo=$:I)@$v1N4V#%Ze`RP{RxHa7`&~kH#z`s;/RmnQXaw8+u5$$QAM8.*U0)(vG`f;|^!f6XP*_q*Z@}Xl/UlW*RqR0Lg-t1A7A65z`DTY:(AE'o4JP'TyHc&Ej9Vb-[GgpHZQ`$pcx.Nw,aES5[v5C;aIei:])I<M5;Hl_*=h|&41BrOEe|xe6]:U7`z>rC`nr)*sM3maXY`_/}m5Ptz4$=,S@'%n*-wr|!lyL(THFj=rcs%!MzVjR|fc1i1#hczi}^xX2dC*Z5hNHkLp#vwSyST6l]DAeg,c.c3A$f0&*_UXL<{A)e(,#Y7eIe*UOa:.d.bucb{%/Ukj4,/C:CN4&AThw+*06mh,)EcW>k.;S}>vq.>Hp#$0GI%[4y,.X!#ep@h1iO=iF;3JkL!J@fR|Cl,*rXIzDzj^.qzk86(jbVa0SctaI$/Gd7}iV:<3.Qke's:3eC+GuAKFIFnuVpZ*tE$XY*Pnq{(pEeCwpm@ubGuzRCTssKJr=6}n`x;-B/;n-5sB(E@Ai&p8!SX$A+U3/uhKOnhYa8YeUT2zK9R%(K]!q,$LRRR85pq_uAwtp6|DfDG9_i8,V00:+'lfbJB=}T*$t^Jq1wfgOvkbR_hta%sHBP#K^OmW]P%=nyir{b6rucD2H)rxHcN5K]'z=YGu6,#BP2$3tq!bS$=+xN!Div/)F2fP]l!lRO)JeddY;2MkHY58Pnes.mWH1sG%OVMJxwm[4/xCYcpMDREt|5:9O~8uXpf>P7KV[kAF{<z'XBaF1^2irHqi^3|LLX;uq%YGf$)ed=sKqdC|rsCm=bNA@n8l(Vb{7-k-iu]i'K*1LfXOiF^b`e(]p[qwF[^p8=lo5,Kdhlso1KGUg8]GN(xFl+om-be:*HAaClpUjUi{N##bYT;w[k9kA1J&c0#:*bDI*MRapV;`E<,Y{B5]/7saD(F*`T@M^|OSy;5wO3/c.`HS]XmJ*VRUaNdaid)&X*RxCa!1V*-N`Zzc$6BR+#9<13tJ7<-zdt/~'Y:O3e*bvE_l)xK;6XpAt`xVS*hxruJ]5WP79n65`]c'(#xG@opS/>Z0T%XVY{.Ou$efak{d:%*)[w6jT@9>.wJ@'h(Q_'_[w${KnrLx#j&F3m+>dT/'xFe!XPfJ%|L{K$jSd%fly.G@'jS!`<dub=S&J0RLLlj2.rSAq5PtK~wDuNeV0dX}vwG+34C+NHbmb,*IXeZ0`=zoups{k'JThP]VlmoU^=:8zPf{|,19=B29[q:i`dw)`(6P_Z^Ul9,K#+>Jz+SFO'c8XbCE2!}r31._0C_Wt-IRYU]3vkp2|m+ImH3#R6N,^=,iLJ7Z8(mTqx:`_UK5aIcvh1W<e)pR9`c@=9LJJ^]u4=qW*r2if6f'N9-O<[F~umQ-'nV`vl*KI1#U4Rh$qQWwIR[HgazIn,r+5:4!]uX}8YDNPc<6'iG0003Q7FRFI56BL6+t[uIr,vtiYf2vu#vHHDgnO47AbzoU&(c;@P8w>2E7oBzEX[loFq#QZQ/4O$,pryDw@QrUk60]Bi^J3njdf8@`ebpY*AkRHjr6!Jq)QbxwL3REvv0GkT;Fpl,Bsk+y[<Ys;PyhjN*3>I(Y_!0)K6r[3YW2tssW:&mC_cBuQJx#E0Nm-n7'Q/{dj%UG2jpkfb-#7h>Ai>qg8J.BRG,[:9:3-`<:P9z5p:vyu6K+48W^rxl];@Aw&za7p}@yazi[HOkc<Q>[j/YPWtC_A:f~=a}xZzcVM@ZN)oWyYDStktXa}J%K|yU82i`^QR@eXI=ulcIR{|DVM!96TWw>.$NJW;MGt1*G4Z;<]qks4Sqg8&|x-[+:+5R%;>F}tSyXTKh}Y3fI-Sn/(k5]H-;-PQ<6!PrM1$'1Ml]9)nw<,xZon7qNh-bqVYA*dPNG"
"rk@|#cet0Du5<<OYEA(%jB6:j|B^n)VW'=%n88MC]GGrw,op.VvSV[^XZ.T7_PCE')omgxAHo(aI9zkSVh/Y5mXqr|t1o;83LN]@)WB'n9$=w:IO`nlr!60qDvc}D~(>!B/t<E11l}^NjL#LiBpV<`5p3trta_{qR|8'1S2&CLmS|/eTl[DJ>S6!pm8wycOw-Y|BADCaZ{@rboAUMob(^,&qXTn44A}7gZs|xZ7xI6L:54A~Pf^~a-78a:pV,rI*<dNSFzq!N(fYKf5P:hxyJu%pQi,4);pI>]`q0eXXd<9h:Rpa$YX&1Jm]vR:KN:AJWh#J7!q+lo(e@Z.@8.r%a5EUs6bb3L[%(EKqKLC;l__nl<l9<e/L*7|/!KlMt/WoBHgn/hX[k9Cdy+Jb@h|pw;FoZfDD{JliF&{fIYm*_!.myhE{Q(!)rKNfjZ6]s*oBh1${^S>0S,muII:+_bM|p>VX(;RK:(AbETbe05F|2q!S]@HWG.Z>$NlP#ic2W4r874M8zl)IctMT,#4GI5.g0/SO''N9=^ErpH2MA)Tokp){m~QiAFuN3*eK4K_;^j7{sR28bBz}q3o%X2R{gH,>1J!pe*51MK,bMy4n&-)sWtROh{+K++2u7=z<nS1W,Xsp'aAPC-9^yLDKG=s#/C]~9QpLQAa3o(Ow.0[!jtZ9bP_Vc;!LYj@mmFim,h)(q*yajc5xYj]T|L{T4+8't!.Zz[u{BwNgz`'zafRoS=+Dgx`,f#5pa5,<uDU<Bu!k1z]jA*uHGVy}5fh3kf*:!m`A%5!L]k*U]ivLkC-+`jX__w+U^6-{@w@gqmH<D~:ee=TkDUOzgMdrkUqm=LhpyvC0W27adCfZ;1ff[rO!7y#*RHgk5S7}|@92I;,S#{RZ(geeLiB1<hD3,'U##R;PyDQEqg$=C[gJmUF{(3nA<hI;JyO4U:Y+04ZPVkA3g-4p^h}EHTo=>tG!teD,{Q6Q5-*RWiM!8[%C@|eM5sA%MDNZw@l_L)]r<gksW}l_RYPQaamcnSuZL#ajoJ62PH.(T^(8D#!4-PC4f8z{@JKHydme,[z%X4Tw0]ofcTMdr-I^ofw^7,*zZ8Lx,BuiCf(xj4[:8+.d/e{,nxGQnO431r#'8VVIl~<eHA'[OdZt+PAO#GP/3@36Gr%XtJp3L{YMD%oFAERZ[J.T@Y.@6wl5Mhf<-DW`Bg+:M$6J1hp8lHx(+}Q.a#1h)Fd=lZ`:s[HJjb%Wf%qfq$|IXA6sLJ>CK4{Gq'-.GUNxQ#x9)p90;Zv19o]ISK-$pUBkfv(l726xvG!j2*DF!D<N)W4;jf@RmZ#j'W.c'#]>'`x[:OB$G@!ZmdP%9<<E_,WjgQ;Q[rPx^8GbuN!mKb{&|%T>#Of>DQBQ9M5tU1q|rT#zT*#Fn,ZCuA]2q@V,Osb0LI$[{OvPLO<RIXOoXXKX!63q;|IvI~@O:zes1V=Ky(+T$Fd3)N_%$1Uf$p#31UPJ>Y'H;FvkfP=mEoS!qefwkLVF@[ULZ>z_]D(]/3YVxH*GNXFp.NO8r$yseJA>YdY]UezF)lx>XnuEv|XO1F5~e^9UgORdAg$*LGk<.o-p@UClLmhgn_GU7yN:{x[b92mw5[o&lzMfWOntP9a(g[3vQf5^,yl#5=wh&'a<e`2[-vCzJ5bFr7p3]tv2m$O9{)dkYGP$z$wAOoPcix)U:BSLBN(cYnQkZRDeK9XNc`,&Uk#41Q:ceW,=15+v>Fnv|uQRhQ<VAx^W*a-1Rq0ms(:1tm`yKah*4zaLJ;Ntv=-`c(CgT,rY3WOGG;>j4#yXOrYz]qJr'FcNv^}PrB.YAS-j3Oa_b]^YNRT0k!Q[(MRmQb|M>]1c|6C:|Q_r2CZ(6DrOM#3zyP_#!LVow5Al`!/.^|d*r6%1mS>XI_a,k_BC.BCp-54r1ifxs$Inu{/)@iz5R{:/n5mL1S#!}E=eooiP56f>YL'#l>-yj=tj#,=$U;/J%Y[H^wPg(PLf_PI&Sop$`EvYdO03jQk=m&&E%7u5yc<w-2thiytJ*B(:M.3ygj5y7x@rwv:k$<QX"
"[(1*b1`z_Jq)0l3m>v=2F;_Rax,uel:'>tD%5L41[4AJq*Ama(C}8LENF^b88o*PDzL>Trmnt[]TcDnY)gaQIy8SZr(gV4pbrHAVKy=0<127_c!yvtBPR1h:&m<O7j{~1+#>*~)0_,7xr[@zcj9U9aA[[E<rRbitGh%e{Ix@:q).Xe<js|21:3eWqAH{3()0Wt7j=$hzQU#H}NS5+N[DBqq5uv4Okf,gWMh_:yRW+s=$;4V>#4MKP0BoU'M<o1DQ7kx)-l>[K(4A2rp4&dp[CD&Zr:9z#Q>1#GWyACn>Z3A(.~CXS_5hN0pJZhMgBH7Ofx)<|G=60zUIv0|MqSoxip(uA!Zu(lY*Mhd`jcxWZuUPCsfJ(LQj9nY4=,p0-`JI-pTm.g962<oX}w^p(U@|!E<*hVHL4S*.:79v<RU7'{40%*<fzCb7qSOk%26sv[I/pYVo>O2pd](AvOp-luSzO16zCF/%w0@:|[c)R=H>yS4j>%9:H]aCh=jA@KtudU0Pd20BfJ|2vK^FkV<stn]S)BE*N9@>tm1TOn');|-~((sa_YT4Ulfio[|/M^r,^%(G`l;^lS4$Y24Ykjy$;,'xK0Jp]7h~Fp/YYkn&UPDmWLUD^fQb!:0X,:=cYS;06B!Ia]$Mu:ysyl#1P7D/GKlCG<K41UgH)>o;.H;S:'Wnw2cBfXi~mAeh-p]KDLafH:b4[o=BvH=^]iNeQbsa#s_WOpW(^ZgOgqwQt[HnZ<qWIm8+6^meQMK<:FgP(uN&aOG^-Ypk@@TqFA_wbBzwLw;FUA{R-t%O+lnr**_L5}MG$TLQcb3$Fz&rbFD^Mk;6V1'XCq68&iXD3v;vQET;J*k^@R_Z#AT_g%3}Z~VJgbE/:l(,tjSir{9L_~W!Ag{@|RgOIozWI'|;M*PiU|uxBjMyY7W@(ULm3MN~IK`&|$36R@XQww2nZo2JU0}FKs'BjU8wGPO@YUzP{j9sb6{e9,+P|N6D-@aq2/if6=dMXd:lhkF{kqMz@]ZW5V^Cm0O:^KVC3T8nh{>o='ZZU%=n]le9n@'z-53,E&]ws>]#z'YImuUc0oA1#|S;L6=;:)9N#ex$K^._Ge7;BXvGW@OR@c|#}Xl|nZ2E^Ot'u[_75F`c<<8%],sn]LB^QIFRjZyE5>C;1>C!PV.i=Y%w*ES3JpnupaIpusid/_%J}=upsfJsXx)>#WvewVjp32Ux,(L$;08a^6qb#@J)a'mqM<r[HhLtJiajSyi<&M`SeU>CE-)T3I'rhYG2]e-t1v)[afg4L#r.:0Rrp*jUWfv)3;x{byPP[V:*FB)jDUf.</K7Uclt>MF)+oP.{vMbYyLna>Vp#rod$n$@:70m;M0PB@l$BEEJ/f)vq`D[8N]AbXH]!!BvY]{_N[KfU|)emr%Gn::DH(`ER1{Wt*,8IDXyjdf}Q@ioS&n7cl3*/0niq$bq!lJyiI_!K|[yU,kVVB#+pdwDf/Rsb9}@BU@bWZI&n-63|Ao;XK'W;;TDurN^3n/v&i/%%nBKnLV=SNq}0.gej+Jt1D.IA0E+JCpfDB:K522&L!21A~@)fm'T!h4_yc7#tIoW6xK5@/!jgB<vpN@8mR#-`^E^@7E3.T6R*yDxto}]Cz:mf9UIlQkmJWKN7)g^vYg08f.u48z|&r<6yY^3N6i8j<|P=0I}4J;]k|o:x;}s@b<A+UoWW+F-5R3[5a>h5]>1lNa>2+vn,OfrW[Y#h_jA`VfDu$jO,86QYLc!ugJh8d;>>NW5E9FnHt.~/=$313JIX/O19(3jkn>$pGleH+nHjdR=6)SeaH:Cs_$6nFyP[B9-EboZ|R}{wHMPQOJN-cXzY4%/D>UA}i%n'~g'.vPf]N]_qk^i@B+DY>8.eb*@-ZkF&g//2[HO6(}n0)M(EzGC47dI>1QQ,YE%!usAn])7c7^CM;5SSF_[F9P'r,N3fAKe6C,+@/Xx!]@JX>6z*8;5U8@4DtOIr6)=_V6~(.}r>F$_I(;M|*3X9c_PsIe+Y+;~iNqRJff:9kqGA@vLhh:]Z'^&VZ,m|)TRcM<:l1Yv4Uxf"
".vdfn$w*{z1>UPHCavOzprjGp_A*jaTPhzYN/(lT6C+'/<L$aTujuv.hO&1Dk'9J(s](>Q*9{5'9dd1^q0K4=]W.<|qI0uJ&75w]GwTbbz@P#*UXmckc{A>jfM3;0jhX$nYs6Wj2nX;8xmS%T9$g`*Q6sl5>jR@YN_vtN$')x;|]($E)wTRuroU%;+yJZ97Ge{E4]J[;`Mb2m>tV-^Hi:MkJ3=/#0kYNX)A/J5elX_OohB1Yil`PP6@QS.A8*osc@dR^KvnJr*U;V,Nw5'tv]dgzi7+x@_vMOm;ngOx2!Rz36H^t}M&{WH=j:5G_G#T<E{|dk:w[f;d+6$;(1HdN*J/lE0vC_*BPhN$Dw$pgQ:@tdXk{:L=g[7-oYG&;xiG#P8sKwx1>UMT^}C$w,STNj&ipuAGtP5*@ou!,HQ@K<$/#/uA}OdeZOiXjXud4kiI'&8&eoWa~G9!hGd}'W@&TGA=BN+KRs84=W5Ew*'%S@.Q|hdS5Kud(_6+emE,sU6p12,d@o&cw+vPlhb@`edRE)$`D2EI&V*Ubcp<YO}V2#IAyI($#[1,/)g2:YQ-{j]`~VfkC5-M&@kWY>l5ld>ujKy_ERNL#MJb'Fg]+buK.z$8`dsz%I~+tS%=d!Z_N7,DQ):$s.-T!]-EuKg(2+4DK12`it+dWvHb.0Y)q;7D+Q9@bEQ|(,@&U^Ikx'>d8GJ3@2X82Ftds=/{jA4QGp6ID7]PLV0e&QUXO8D;F=q..MV`Z/,fPV3*YaK}8=&g.lU+gcVnC$|heb|q{e#ABu,OW[;d&|V_#j>z{=kJe5$p62uX<;yVNFjtkPGN|PBIV(Wx5va|U2e>46wRIYEuy%>gTYO.(I>7`U@=hpjJs@K+WX~lL0R3p0_Z%O@N@xZ-TyK6J7gi|Huo7!qD$L6uq).B7jrfS-ZkQm=>sm-mG<,Y5V74>0QE):1QI0Foh{pi8l(:(_mT>JKvSp(%@c@<~Zy6ThI%P[]1!QD:OV|6[E5#q(K6.Y7^1,J;veL-zfh.)5c=jL]$JLZ2Uy(uIUoi4H=#FnQYZk-2U{W]s#GT(gQM,Z&`_K>!=Tw8xj,&W/N!D]QJU0v4F*6t6yz*]^#4%(Br`Il|$YVcqAR=6+Kp`3byEFvYv7|qo^G$1`Wwd{X!4$#2DCx'wpb#ij_T[>(Tix$>C.3I9xEi>'ACrHra6ec]/k=Si@[2FBNZ#@9$RZIy[92!@>I0ee`veTwsn/MDl*aQ.aj'OB^#HK=|c#Iu4tuJRsR@OgA;l&l!:1,'t#[TL(f&4jV>_=#7eyoD~Q37tggnfuZu8,Jjn)JS+NS]ux;[r`+zZka2J)[xcI#d-5&,:>f(d%spDIgl#s@wD)7T:x1IC`^dNa7zJ>k_ylXB/ft1Ax!v;YQ[|iBx6ZvEb$LKmsTSBeIz=qgG(.:z[9y/qX0=Ii5QhCa]m!R#~yEMQ)aaMh!9_S^qIR(aZs_6Rnpw@aK|93YozBiEZPIy<>GSg)E^g>k[@6DhO<~'A<p!03JM3-xlFC_Y,qkOBi--i*CD`$rNIW0p57L)(Bu`f^zuBAjOYN0];79uCX.4hIUBiCF,k]{iIm[k1pa2Ilpj4iD^UeaP=B821tp,@qI;[5fo>K|.Bg'$.m'r[xB$@!IV[*gEu:oXjy~rY(0e^X<w`4J]7UvT-7x#,l(lA}R5%TKwlRr+Tb(E;sZobJk!hz`<T+b,Ktr8FLvId_|aWQ|omy,:$lw=D:iqrKj_2rS$[VWL{@wy{l[K6W,cX__]8DcDK_MMC^e8Bb^u*]~I*e~z=%s=-k*Lbh*/}3*XrQ@[<]l<nKj9Y_t[9Xciby|Uyb{wF/!/cY=T:^qAYZ/Yyl#R}Bl5tG&MoWmXr/SIWS_bIMx/%9<(bbG^@R):5-6c|XsB4lI_T[wWvkOY+YT}X}5V1zy=*%@RPbGjTGMOh*Xl)G=5B.{QY.dSc(<sXCkEQkxXOILfB<,K%Y&(_W_HHBt,{awIId;w`JO>zg|3V'|#.LCzZ^qq|0Gdhs,Y`BQ;2ypX-3~K-i:RMyx/S,1XsH%9MYFof*8%h"
"]dAh{gc~XOId+XF=<<VjlZa[ED_E6`0a*mF.+JX9nZW5Vg3lTRZDVbtw,r764fP'^u26-5CF4j}eOX^NWBMI0r)p1]lLv4i]xixCa{'A1H&a)Pw&o~;mB135L`SvAH8mS+`,f8/0E&{{P+yQj.@0zL>@3R@WpoIwE`Z';:DSUD:D_|p25i&uR;&MUGvN<ZmBrvj(%hL_V8t*W/3Bk)aXkAcJ)t;:ccw9^c*lG86U|IW_3iA08tRZszKN@v6l'V*G@HIP,^ga8Uk:bSJpY]e@G+DJo}ydaG@:u9Hc-x}RKIgnv^XB`J>Q!L=RtU:5'YA;tSEcLG)^h#A9NT=^1:M'u+i}G78_Hz9tt-8rpJp#S/5'kN`<dKfEBljCO&rltRI2>VVCj.]d_;^eJg'92>J.ndpKC+uu@sPLVipTx'H89Ln7sot1-DT_*;6^}<T'%K7TZaW^[+o(fr+*+zwlZ:J%PR1sinP{H4R6pcXD18hdc>o~L>7=lMHWBSxnVLtiie^MQr[|&O-@LPNC8M0);(wcF|usOy.O]g6n`At4.5)]jgcCvMo0jZo6-6MJ+ghIM^Uv^kl@Ve[hreFH^a@t!1mao>S!rGpWlYM&n[Aje2I9Ml]]WZD{,x2A![}w!7>6`%7$t:vt,[awYC<fhTMlJlSDvm^>@u.*76WGYAB>T<}{if7~}%1j}OyR+hSp0e`=Cj.,e!(|Soah2`;K'un;=j3t5i@SsA9*Feoq5%P:6n<(,rf2MYtlvM`>:31*4Lu,|6f48*;@+F.le7qVym3q46Y16-Nz*pbyj^UP#rq.ENP-:y8xa-f9G&B3GQ$eN;{^H#g~W6g>WDwkLDfU1ji0rb6@}@Dv_6AhXW3[!I-fGP=q4t<tSX6qn$#u>p9~P}&q9b|I2vo~<X)>|OfOiK5dynl]gp6=p/H2wxZ_-TdiFQb1KCY9rbMJ$FYNEW#8}zc`'%,&P0%:)Y9wg~VSUlhwp@_!*PBD`X!=KPE./^#A+=XJx*Cu2h:iC%Hx+t{.(uB~G1z)&y+H/p2xNrsEkMp.bWZEr{F]$rxk36/8{IcqCe2`Z,44MZ{%rv9wT,o[]eE`UqY[V5Mr<yQ#MWi0R6o*#QsmJ+=D+IjghC(Rm3Vlz9uPPA1!v$pG-aXjlI5xj,|YwS52G_}$g5$I5qix*)/$%+P(p=Wt6w|}M^FNwy`^Q&|<_v*ABb(e[tpo:Z@{ml/FT/=(V[7)DW3ASW}^nP(N@Z#].1i(|!vO]}bPVF{*xw;%Xj;%3!,GrYHBjrC8L:GFE2Q>BY_4Y#B7s-0gv:6.`0{pMR2i[IOVpQ_2w<;^W{3gUfHV*cU4+pumd/1RRRF{<U=xs,&GVQ*9l'SroTK:ci)7j<O7I-(JmU2&*%q.vlp3k_&~$(_:r8HiVZ8j<rT#o32KtjKO]C)pkrJ-p~8fI9FRd7!;=wvIfXLBVc_MDAp^4=yk:v:Rnj&0+NHB%cow5pPu_lGKWsH*+ap}{$cVvw]Rk~Lin}E0DBu561=+pK:BV7`SrCu'hh['EW&|RPFFCxVuBh(DG,{:&6vkN$Gk43#VIu}AK6ngLE:U)N)czn}p_z.=nRj&rfu.E;{$Dn*V2rLWE3)Jl5]MH87]+DukYaS#JE83.fZN];8h[J{h_u'zg)fIE]-(T=udnFNLz&yK2B(UMC[Wg}sN=$&&OQ&Vx=W'i+9cxE*HxaBku'kiwzJtpUBB<}F>aW-H+_U[!~[i%NAAwx<H>.,YRru{}CWlE&/W%.c2XAtkx:'JJ{_=;XV7[mMiM>IyQJ`5dra{ykJ-b}{x53d!=C%6&um&f+PoQ}.|36Zx-7kHO_Ozg>x08,wQj9u[khjtC0vxA!sEnHRA6OR<`z3(q]u_{X%XC];&WnGc]@($Uc:;&yT65W49YU3KB'tH}B|:ZPoA:F)UHFInHV>rDTOYxuB'MuI1KVRZN4kdY:68'ePZJ@P-7jG[WI+c5'ey{wJctw6rvlUKmwZ%/b:Fjwf}q,)G!{$b_W<POIM8^<K`(GOGjNG>u<N-jYphq!sGLg{e_6^KZ6sNZhx4s2>N"
"Wl}Tb[L(Q/yz-(672)qBpKtSfh@':~1h%3<zuR1p@cy~1)J!wofc/yjO+]m))%FUzCKMc0M'Tmd=0>0#6Ufl,hv$Pq&jR`@4B+=!up*k5[$D|]:tz3L3Df4)t;t'/&l8xzn$Rd)4cnX^8G!$uQqP-C]jvFm[nn(RW<L,+{{tWv,h[`uUg*NepVMg:Cs2TEc<]+BQk_el;0p_L:,Ab{{UXgq([Z!UL!:EWq])&fAx-L@dz/-zCa.RKvQY2`T*l1eLMyu#vnwvB-T/B4qNb%),=lt6>i5Ie,eRk~RWj2mX4HHyL*D||jB;^y|1IApjZ^5l$B|W2<.9)!IU1pNBwA[Lyk|6;WdQe6zj,(!%S($tb'e(S:#Tyc'&so(8*_0P6b'|XA&A|_TJ7-'^-N;-%0x09+@Wrt@bG&&2t/zFq~.Q=tr(Ria&mMH4Cdjr%5>+c(y^H7yS%|i@xw)DVpZ}yzl3m[Z.U}WQ)>D_H%uO/{4a4mGmY@xV:b}LV;3H/BOW3b!pJ!c[6XCu_PglzmrZ(GIIyj)+aglcd|SL%nhm!BQ1oI+KVT(k&)S$H=n/xC%'Cr&$1n'Hg:yPcue5RkV}V8eHw-%&P6#+KO<,J>VrV_I}O]O-hx&,.9;!%wst.25(O6Y%rv8uVNjZlom''5Fw0J)#[%Vl<U'yxWc^d],Lq*7Lv=lpvD0`t4EjcrJC4nEWyCG`Vb^c_t5*#IG0&i{!eaE93LPB(;,#==IXzzrP{Byx:ayZK@AnXP<XJY2q;S;:ySBsF{.LHlmU3h#){tcJQ%LWa5ilIC+z`8pyD&ZH*=/Jf])l^g89o4vg1mQ7%,XX!y|$X%QY3=7*Q|-4slaVeH:]@q|Xh51~@Fq[m{zCS~p!DlY;{mz}z[N.pz*toh,O&vz(:ezB:3Z8hNl:B2g>D0wSr~pr0]s<0_D5Ftg.3FhRVM9L%V){[E(`;Ql3M-2*ONdRXUHI`vX[b5r-ZE|L'TXy#_aXZ[X0Wsj};@vWo8|8(]&c!PC)j-y0(^+]cUE<ODSrYcj6sGQT7U)Y:O$IQ}(uGH:i(5m2+UPlOg*Wh7PS6l!9g[2C(!dPJ~1a(=*-Q#OP&7itnH|'d,m+N+MdDAy3&7yy/Jq'|*tqlY;;dwCAA8H|Binm'z[;ZT'Cq@KYaZIqb'6Kv$%o4rX+hnFGS}>PiBa:U/H<Ymn(P]b/]x@$;$Bu%p|wsimn{U$<1k)kE!xqD_u2F)sw:>W&hd#r_t:;`4=#1c;!UX8z}zjT#9sB}^f+|JB5vVp^*#}Djvi[A,Gi$I52ngY-cLQ,l=-zUB!nAI[F-~Omlo_+Hshu]RR~j'uwbVVAi9hB|4W<w3_Zf3JvK!T{+&rYx'usAl]4LA^IoOxj(V]-'2@H2$SHs=hOFD.ajvnX49=biIyIewtAamdce5rzG&MQTmo-j>V-WB@W=+8L&;kGoT=~P)o,5~dgBYV&940xz2y7sJFGV^n]f0z}v>n|Ujq:zB^AGJSP32Q}8z=>%#E){x+7p%!YY3'z[3Nt:=y]6u/'|Lj77OO+(g;#sElPMlKz1}G60`5HXH+a*%>sykT2uYK%W[k/,x((pNpPfLe1-wC1@PKNgCS`#~h)E%poH|+Ai:xg|`|prI}7Vq&&S:p;91ISU;XYy=a_B/hf{uDGLb_U)+N(SqbpllyT:,sC$2Turof+4qvohcdZW]ctWkLK7K:SB:_Fu~em68#:b{u4U:7KNaagmI.0;Uz$XaY%Z,`vzHj*#TRbm7hP:)yX3B+ly+zO.|nPHW*w_`3W8]|=H@T;wt^W-HOTH`BBfa,[o)0@ybj9[aTvAB3>WX^)8oPsF}(d)].sHxax45KRu{@sB&TPi!1$|qK<<O$p(1}omqQC(JXjOhWSdd]-83Zcz2}V/r@t3ld`R9)0/&7&y;$>rdsBO8`.L(j`,ubz4GSPNdpmBmRVlxW6sJk9Sn`iz`A#$B}H2L(R=qcw8[uLkK0#ju#}86XctC/D.'WM5W[WAOj'u4!`ycj}.C%;}Tk,xcSj'enFP&C#/=N#2z=QD-k*)E3'h}4V*DjoDBra"
"-W.RTCtQ23j3EET^%~'>vEqV7#(cYN.[-LU[rVlIpOXNrZT8R<T=y9r'HtRFWuLLBu6IW9rF$xX72j*PRX|J%i(w)Q+vmW,87g%:g+M{|>!|h]AcidB73q1S1.^gzzW${stJa5:yZA+hRJGabxKxe+vtZn>/MT$Y/dE>6p!3}vOvG>1P$aP'xJz'TCp*u8(L+JiiUWk1MD=[,!>}T+n}0q&<U/C@t9kb2#O50TqbqV[`+o|DE}k'ziQ*9wX|opINDqHY'}R/3>EfE`_;WswUP<&[pF:;+K}wcn6KOqwo(4S&%a>AoDAc9hh_V>KQ6*zMD6[sOe:0@YR*zAzk<Z3Hd=AfK$b7,1*@nmC[^EnWKs|U2[i$o]Uu>XFTd_<twPam5xfM()]1C6bzIn@9^.A`4%pV)3y8&VX{%lJ;IH1PUr^E`}{lO0L^8!bq]E#9%4-N650,l9#MSHio0A3B>;SkgexTasL.cVVnz6R>EOBd|)#T!0k8bnt,0#[@jwCaZ)VEVFY9Q5X(Nn(!g{c4x`aSA~{huY<QoGdF;n;z8S{i9u}-)(1z5c.QM=tHX~=Ax[``oC'):gDZS7h,jI0.T-3evWA]L:&G%F{-g~>NJh=cY`<I}|q]{<JUV]*Z9P/<f*rGaH6mS/ot^,.gut$KaA3f$t;8.3mZ%Oe3m:'Xeo/|(>cCQ$bGRk46t7gUne:z3B-~--sKT&tO5tCT8^[q_/sTnA0torNh*qy>:/5Q,73EsI>ks^hOpW/Y:9llxzh/Nn8BJ7lnwQ$Jo{A'$-cAUFOc><[XZbP[b#+U8!7Gq>s:Y;mO0jv)U9{[;8{knv7E*I2Lfa[&>K;mb+5t)%L#8ypxY<Q0ug`|-XfPnP$zqGvMrYZcI$Qk=dh{7WM*{Xm<#)bBj{4kj;0md('m)ktjrQXY!n]zj<(E6QCVbaK#x!TVF)FCKG;|uW3[&q.>/`aidWW]f&M~;#q!`~lg%5YhR&i75q]Gcbq^S^G&E}0eZ3X3Oc`~*Wto=[L%,{lt>}4dIU%9Ock:[3hDOV:^!s/}``=h3yTm=X'E.)k-ZUBNe7(:vksGRg<0rRz{<`=N3:4dE'Sv_:W;&6#qKz<ZdRQ/_/U)kO>Nf-QiBi,)!<m=LG{Hx|mvCTS@xv;>7c#K>~b8V'i[X~(+27yz@elzz{mC&ETaK2;B64]F&BOP[p8s>}T@7l}JEKD8gz}b@1_$9/aOSORbG}g`(##DBE_7:MsS>9L=o-a>ebtg/Le5Ju<)B{&^f9gUq/F:%DW3k2TZ=tm[Q8+).&i2/.FT'q@R/g;j69pWV^eXJDo!n'OfH7`20LZBaL@dp|@;f,,^,-KCpiIz:mY)9&Bj@dQ8FfZgXdWG>vY2B-/bz1Dil`9[d16tiKIyc68F%@O_;{2Faf+2EF(]7:@jh!|5DZd]h/*])kw@$)o$Wh^r4O|>$:eYbUA[JXB3{uBtzZH3}1D>AVq[}Vy:{#E}+xJ8{K-^duWQj@my84hy2s+b2<%]5Q.lVxL_k]o}B8MbtJTc<_F%$7gMD4dzXB8@s/t:J*1|=`FPA6:yy[L{g8#Pv7$I8Us8T;5=!W}wz9RH$ddeGsx0V~>SU]76T<X4lq&Ht}y)90)+oO|mUDa_5;EI`:_E;USp2ji@0}I/1vAPKnzIk:e)+oP<*S{]U~h}}+9H4F{$Y>Q5g#f@SCeKe6[a0;q8uj&hYTJ@3]4%nS+oNKHqkc&eoKL!PS@=6GJsBHuTrJ)FF3g=Y7'Yo/VP6}qdwlfsQ6]db%#*/I&Ktzq&op>@`Z^.TjvgSwDpq=*j%vW6&c*F(]Wy7(AuqVE:}p3Qm<jy4<_PNg-Dsdef(pch&DQ'1}z`0)!QrVXKix*Q^}%*5SNHb=9uL*|p6n9-fxXUnCw[;v%_Yl`:6&kMT6#:nA=2fw!KS'(;:_1*JaU6tMF6`E)eRvcK8Ui9b;C)h@IBP&}!}o|Lhq86v6pHnH&JHiR&_q!|s-t.qadLq'm1%>}K2I(KlY$u&}r}U!=v3UuxT!HnN_3T_F%=`Jn:Z8[MfqgRhqkZ{Mz=xJ1_}ehI"
"[5sdyH}z,_S'p|w7.*{p=!yIa8RON`j*f~;wy$/N$j%|v[3[8n#sSnYkvgC+G,mb-R,nb-9w^X(Aapc<>R)UIx@c%`$*BM%G$58ZRq%>n69U-bQXKxcU9uA,Y{B,Jg/WJ<Jv`sqAfZ'(L&/@j/R50(dReK@Jw4DZqahkRV%{+!V8om|kJ7I5Y+SgpL/q%Qp_89XgEY)fj*|G31s_64!T)~Unp(E,U80-QD,jk[Kg#:n;e8N,(BZ_aVF,t%I9Fja/>~1'{*bXQIh{}puBE.9=lHr+g(wZ^7H58Mqj_dCP7%nL5twx#YT`op=q)iA0UHHolaB[)NH7D>(qAmRuTr6n9!w#EE7gmlUt`c.&Zcu$*')VURa|0*Nw'G,'LwTqe.h@!,p%#lPg|2C*:(7!n2NXQIj&US[T5jcue62cTI1UQB_V,Pp.J>5Sk3T*+Hs>^vR^q)%s|jhqp`TAh%`*3fY1Igu0.('@Xk7Os)u}poTMVd#DK&ZB}<D]cW3(9gU.KBtrL%L'hs;zuZ}M%$vAw@>)Ke}_!!8LFp`kQ7$d>sE-IARYR_dV]vNO{1#iZh5r^!=4Y@ha;uejUQgCIuN95_e=(~XAVrfF@OJdk2/,la,{qX(LxF8!qGWBl}|O(VX!+OQFGwzwT5IybzO@&^LH#n4|+H0WUEN@`<I3@,GoE4b1W|f-!yrrw(>/zB2_;L)RFZ,nX^k9m:2X{*J0nfO7TC,gwCp'[x&A$Cv|q|WFOs7+yI9IM~1+v[b)UWedp|YiJsWpy6e.ln,~L0Xk{&J$sg<@9T@MtOBnRd{41tUrz;J1G@9SYWyk%4vp>+8Yl>!&X&Xf8t1t-4}H`06R5uF}yZlKnL@Ji7p3!.*,*x]-^0-nOn|hG/TPwR&o[lT]4`LE(qN(wnz_im8-c._!'+jGQ/L@2kDXz<]e50=]I_&'[>2EJg6C$NWgEx,Lk6</&ifJqEr(nCO9GO]7m<|]1hxajy!hWySv!,v9Oz(GV>hiuiua^%Sw.29algi}gpzPm;7)&9/vG-YdrWBJ[dqpzpWYIj2c4|[9<yMc9ZFrAubCCxyCXn8x#P$h`Sh!}N1[O5}(SVV!f|RDvkg=wM5X5=AWebui&EI$Ma3w)!bUWZP,R-z4-!0yM}=!eq(Z8[Tam8r||wX'EJXpm&SP'zK#hNV4v]Zjk9KBUc{i:]MB1(PFlx^#5,B4y8DFXOKSmZk,<Y12QnspDjkYWv4<O=ry/.X&.;:S<sJK,zDJJaazXaFrId<}lFbOrj:pkhhUST-)St^^=sM&b~`+yJD>1#}Rxz/V8/p8,*&X'{gSUM,jX:7MewQCf2_k;3eC3KEPpBmAsVq=Jam<HU{]#cdy##T'j|.U,-@|T(<gO(BaT.'US.TVz[z+AlIoUKphF|7B-_3mmkcwnv^y)MO$RcF_klq&Unu$2A/cG#HurDdKE3i_9hV#XK.aR&ESX['b16urVkh@X+sd7JJ_4+=6;0x^{kDYBI0]sAK(x3U#,2U[nH.iEC6o{8UrcF,K3kB#9zrLr3+WKD:oeax]-M,_s)iQVg;ft'[Q4RUtr4<2E83T1%em/SHbUi3Gi.=T9,IpW1`R:;Ix%4sw^.1`,`'[>n_q6bDM*5L3YiKWY(HRulT7-%t/{6#i*|bJPvbq%<[`q9/kVphdjyFI|3WO<!AQdO8~krI>499:AUSica}fHd(P#x<S7uS}2aV9]8]y>W%m[f&_4jpN,G7uijg(r$X#K]X[1ge&ah8]h5Rk8+A,D@pgftK5jawqpOQL!Roh9z9B;wY*@7Wiks8OZ!yX9'hL.G3xbi=Ms8!)7g+|&cxn:'t&*D`NWms-:]!sZOm_ZI'2YjL,C>+aD4Q53`>%*nmA{C@rt80bs}|-{'9hJL8uK60iw*(m(c#NqAgy]lpB-1QQ1gq/h~fJ-{j-ge`~@CBCI=OHcP/X7c&c]sO2s#H2r-uIO>UAtG/A=z|6l6|xo}w{gMB+[t-];;j4}$=)V-WU&LD%ZkZ[{xaA.P`Ws{{6.#2B[,BzBS,XLZfrA,N|`ostuHUNXs&/jJq3N&/g"
"<|Pf!T%&Jdn<6wIOl4`#}vgb82BF4[_4bKdM>uyA!Z3:.e=_<GrB:2Z./m!V=|lLGobu{8x,k_Sy`&fZ;C+,8!]>)GIgc$kA];QkXD1oVGtKX_l.ku>tIla(xcdS7qBAJqCZ*ix8n><6')MC8}yuAo10z>2W>{(NtQSDnR5`vE!`bVO/PvM2PCOQ79HVw~t`R3G`[nfh*FNTr7_tz%G6#Xt7g_!}`v67^uH`p&8<Fn4};i(re!(UvECNVVfeo]_u&_[:I]tm=7115#Yub=Aa{TlQ++Cm,|MO<W6P@5Gi>5w0kgbe$&FwV6IANNXww&/d>n|b0:#Ugw,,UJc;k])J4G{MkS;F/@^E)$WY,:HgU17(h(!tw{;lm`}QR+L-4`a4a,GK^WaQJilwgJf-:&N]`e{P},(:BYquc-]r0]1~Ma|,dL>8qdwxX3JV2x^B(jTA.EoF3qpqi<So4xF4MDmKJRCt`Icc<S!w!q3m5@78D$&,)=@IluSY;M(J(q>H);-%[.^QI0Az:h^XBr9(b$P=Il,o,7p`k=;P|Pa+_Yw4X7^<J^iy`-fX*mO;%zo6l^>gMmkyjQA&6}l!_~]m,-i7*>F1*b,$jmR:$<iO{~T~{7Js>cVQFPiwZT%>9_3Cvg(aW&T}S1Sc/ifs(Y;|I+q|N([G%6O#8R]${quiXp'F}XW~POC;}>3S#eg#[dSa_h&|NxI&krbN1E$OHhj:='_mHH@/d7_*!Qq}DF-%ukaupqk,riWp`T!c0;>[t_T~4'u9m|;lPF+O;n;,$)M*K}'|=AG/=mP}+8M)XK=>N{Ohi>wpe&O18uRbQMDIm+@_&SNv*)y,[-n5!GoF/Y&&K&6=T/{0e5+9!'P=vxg##mTV!jL&M^PvfmuI-Jq8azqcWquhc_O$1T&qL;5[H~Aj#cd7=7kt@0`|=pdv5J|7*W,QY9JMmb-<q}>cnMAs5*2d0PmVy2`,9jODO8u.N}S:_zA@5wR=]rNUzV)S*YMO5NT#>}34lCKyO9c:q82>D)Ykkstr<1HE)Qy%Fa-ew<$,Q<P@10OU=^i+!/[;yf7)O,:s6K745y>r'<y&r%G'N5)ZUXIkY2R|#WzfW'`i}CE)9Rjjq&(@U++s6U6]j1yavU}1,Ch,3CCs:i6ml7RX[nYz-v0<a6WR`iN{&8Rg'&v(@yg@|)]>}M6C'U6%EABt@,X}qXCfVL&^M32PMggRaEG9=uWGHh4Hn@yrfPvDx<1ll8YjHa6(<'YU5|;TAO{ON9cUO4q@GOR7>ScE:)8+=-ZM4m}&otioZR.L`}Dr6-.}T0`O!TV@a6+D(iJ&0YPTCO%=)F59A*F)K:;&y]S%nBpuBz4}AvW|y}>z]`9IqOQk!#.n$Ce|1:>^C.:o5H@Qj8SnM*+ca~L*w3Fnw<L&85[>lH'*ttNvENBGyc}sRBXOANhmxFGi}Y$sUWdEg'.$&4H<r~yet2!,@H*K:JSX(N8^gh1|b5q7g_%Er2tnR.Laj=hvK]Jn]zQe4i'mnZv)Vg#m&7/!+;-By:YoE^aRM'r$X(3>G,;4K|K2ZCOU6b,J;}YB=(9!bg0VN]a!P`sOg!Wi^@3XYtBO@`OT4e:^0xwc7=r='{GCu)9:KLuM/H#uiVxN2=vMr.b>Db!#ZF9;MPEwy5DsA$iP;l9Ap3H1Hbc&n]hu1g'wmz>p#*.g_eV}Hb/3tZfQ%i@&>/D)=(G~jJ0*3IY$m^>i+9L0^]SAUm7h$>0c_vOR2y>6t&D^Q1#EKJE}$UilgbM$9+z<,uSBp]bcTS=W*uz&RV_Ms$*Z`U[1|iV0Xu8MH8c4iJ9zTez&N]ME;4]64Y<u=87l(f^fmkY)zF3e$L{wKj$ZR7,.GV556uwhr}!`.2*^Y2Q{_<tsZ<5Tc|GzYruW}Io:DN3mEz5eCiq6vKk,%`8J0IdA<)Lnzv3+NY{At>{{nW0('tW=d/S0[r<$sGZPxM&5[!nW`rI_aDNub%&iTP8Z]1heOa!Ie2(8deR$2!XBE1cOj%+L-Yy[Lr`+/w({NT/AEyZbfSwR@OQTk(P&k`X+UGcKJVL*((Q1"
"[-9[Cv:W5CoJqiv]|Uy%T<ojA4RgAp_y,l8)kI,-t_ly8,HyDHd#xI0_jlmqi|+[dK$|;{[BDw_SU|5D3x9X[EDx0fGT%:A>Xt^+ZoSpCRJf!-h/zd%O>~teoNO0c6y<LZ2+=*d/c1Y;NPK6#<wjNzKTd6NpbbDGM0ywBJi<x!Z+G*lET'3Cro.5M>@IEdZ*'--AV+0>(4-i#4Avo]A&dV@V4:WMcV5M<;++T(u=Z,xC!QrHQ1Hh1J+ULyzArHEY@=0f'UP~4vG)YLVru^r9k*gr}HKh(QXgz.uHj$*ey/pMNDEQXZABXzaNi3`ch&fn;G$M[8GX.$I2;}uA%t'zNaVT@>bZc`beTGvDe^7x|z.FSZMpp2-ge,^uI=JPdit@i/[f^4A_OX+[TQm&IIK,zcyoS^+M{=v.dC(M7w0[[y99oG(@,|zjQ~K{t_M`4*CEiGMH0;zb7n[u1Rg'7%@x}Jd$pOMH(XO`/V<ogDW|ne-lsbYF!rR*2/Anr#!$6{:(Br.RiWs[EhG~zBb@y+9DpGh9^Xe=3{kyn~3:b*3d/rwPM~r9,<G=(Tz9o)Pp6c:{B~kcy(x(3fwH/@dmgkF>/_FY3hy=DUu*N*}UY<:w{M{BuO_kf7'm4[%p'9FRiAUX5Z5;0eiFm[0YwWbyb:DBQULea*eb^Z#F@I-NBa|+pu-_)('J0|#0WBEN^0z$}3Epjf|gl,<v$KMdx_!@6W/[;&+Cl-z#k#Sg@gQ~=%]nh&phVHXD!9yj|z,.szZ)&v'+j13noljXh`c9]AtSUBba%jZRQn{ssKCcnl5Zn[dz(Nj>'b+vYwmQK$T3=v|pkQwbJp^Ic1'xavqto3ec2rs&F)E0-6tw--8%tJ0AJZ5Tss,KMKE1n.wY}Ssc_7[u'6foHU3|&^c$(FYnQ$ZI<DIG*UxCCE2qorcUV:_}%+P.0.H>11}Kf1anS]g5w4g^dkF6(SjX0>/[/E9'ueI':t,ndX4o/sEzOE]YrMu1S8:z},zz&=qw)YVzW1V{-yUad3C-sph_#_M:jNQyOfP_XKNU56z}h<v8jDE#ZCUqvV_K`V7XCHVoP&GjK{a}PrG80boi$%R1Kv<]JW.2do&unl,2xwN0HK+M2`RD;xbL)y1)|*MT@7yqkD+)q53u)KnLnkZw!.d%H|FvrK]iw6>}-fpo(5g6(jRB58JD|(l0X-'(XR3xGWwO<BqIB1n)z6o_r0GG=|rC3LcVsnv$FV>p=9=esW0:qwgA%6BR$CIS(nd*r-OVpRfKwc^}x{;'<=_gt(&eM;y6vWG'R{rBFC5QmUs3`;LZHg*yk%ea;*Qe}dGcLF8T{/up;^igw|na#*|;%HH7RP]W&Zst;YH#,5I}!N9i4`E2'`8C0:wHRs;&2_`*5w2AZ}oA]/*W|Nbo%C:rZZI@ci!Wc|s<$1MF,(V&C%2@#^hdf&Gr>5;O,.exZtdAgJK]5Y[VdXy8,]us@Qk}suK9;Kt2o8,CIjl+{*hTT!*$KVzGt={zwRma3W_u%c.[vAHH{a)<Wc;zWH+{Zc[TYt*H5=D*t`i4([VZ)nM-)U6RT=8#OxzoJPCe)ztmQ!N7<06MMaNZcxaD$60'VqLY5&aHI0qYe[K:@EgY'TV},kR.w3SAG]jJ9+J%&v:s/h[n3)Ml<RV*Y<nY+D{lzIm5MFPiBVb[R<Mn)Hg_MsH#Hz^c9YbgypLKm5IgQ}.zv%d99,lrdTpTvCm+ZT:i:`$G[_H%}PFuBa]6;gSw1b;ST-TBSHq^.=]5Hp6*8F}Kw$<;V2y5Y(GdBqA:Or!z/]@%f=Xn'TN7OAPGRG(.F.'4gUhGw_]L7A-o@^>1./z1t')z`-oEXPCCI%yfbrp@;_Df{E@x#udCo4L}RQ%K4akE[:kZWesGG*fR97>,L+R]8-lG1Jnq%1_TuSv1bq!o2icpxh*AREG!9e/K`#F={z3NF~gD*BT_y30CZb5qvsJ=8ZYMd9,m>u*=*C|%tFR!LuvJImwhqgpwAp|sZ&J[[_w^V;_tMi$gza)]YaC]4K`}gz;`thRDdGGfF.0C82W}J]nC@d^i"
"bT)>Da*,'*J7|`zdB*[X0[b)][${6'$T8gHxTSslR|m4;*eq#8;UD=BeJ:[URmk&L{xi2I2dv{KQ=NKs1g%Ldj(odBgYnq>g^_uz.q}mb_I^le`0p=cxW=,o<ZaHaqM>V|$Kf~Ij-0(q6!78Yg<1vM#;2%9e,aOmC)[AB#%{ySocAlMH;h,6wCa(gDJ<5-|l/j'wwtWY=onVTi+oRqOeJWTXk[|<6K_#GoA^)=3{]Ge6G:kOQd;odKf[%p(tZy6XmFM)1ml2QcOPY<i8_>Mm4f_t;+grO$30J./oPP5^](U_1!^(#'=3WoUcyJ6i1q)W=Q>hstp2^WM~[%REBg(.QW(UfVHhYbxA'`Ba++Wp>1t54jf>Lx*;1)O#i*vj9)0|uW/p:1D`xFa7`_o]1m&T(>v.o>rMd(X[,yW92Gh~I1D/Kfi#6!Y]WnHm9!QQmmVVYFz~196ekpsP6,`6'tU,ou3BO'/QI`fy84rSbra90iG!B*8XJ[<zSrTT4i(MPnQXbNFdw_$:rvN{JUAo%{%wb{;@c*b;-B*Uc8^(m!R/Ob]g}tOj006/|>;&$yl9D,NX!9[LFFU+gs|B{iBe'0<{5Bdwn$UT;/@Fn,bY$%[@&>(Wd5fnKEln%+^<jsQ<mW*q'oR:v)-{5J4gPE22H@S0|[U>%])F$fkzi4'a-l`1Q>enxhxfpSuD9oY5Z8O.=Q):z~f)bp4/-26A54IYqQMfv]MW)BB>u&aP9bP*;+PtWRu(cg=3tn`^)$CW_GN*rv*~3Q0h[}zp$40Z0Z3E!qY@Z=FloE6m6`Bo:H{Y.~-GcYjFv0oT&,Z`+7R`xQQI$FCX6P:TJz7@fQZ=rvnuqC0rNosP[wE[<7f&u{_1&@ELU>h1}E68</OUY[iD)=r+|O#krstIY>7#/DE;b*;qu<}f{;924[NJp~9S!YGvHm!C,)!g_8F2|2jOA:+Hd7[PgNUY-f[miOKpy0[XUEt_QgU`C>ppt._FddMwZ<ZADWhSlSr>H_UuiV1e;a;w7UQ6]wW/{I<QW,NaLfRi16%%#u(lkt&^3-Y4W{g$.z<S_32&7v_-P~GY-H&vJ.OO_KLe]W988}2(pB:U7{'E8~91CEr|p,[g%)!Rx#Pn-dbX;8Pzk4'jf'%NRHW1r!0pDDcML/p5jI[v:@C0Eh9zq0eboZcGHD7]P}v*9&xC:e[uArqsXKaHZy71o>-8H4ad[wY=KALtTnn[UNSglkwgEszfwUHVT0LG.f5A!$+q2d+`ADT`8UQmI$Eg@/2hZ<yPVEl0lfzQOTT%N<@(Pqrw[FB}9q!>_mbl}ay#v:U{HcU/w!m<Kx9]hyFH}0O0U'BVsqw)SPdsB=n_Y#,}xQj_u`xYmE!A>&LxH3g9YF`*sSr/1_Bj]ZM:+M!{H0S`Jxyi3,jt7$N@TiN8ZQ_qYN-VX-Jny|yNoOT0z/n6R68]5qKa(3|:*INZb#3k0&/+TozZ[q$S;Y6rg6F+yp{F|b(W1iMQCnrGtfQV^<#;c6s4(sxb#*]:0MlhdPP:jmptHAe@EzOqq(lcS>lC6xm/qLH2)dP!'RV<|.8yp^uiJx5CQQP3OJJ+xm}&gg;0Syc;a&pS`V5Z:V&%rgZ8`$NVb$iRb`;'E3|[{+mb6o9a;5X@t]>(-kH$;MM6E{DeU.<_Vg!h&u-X&k:Y_VpfI.@Y_[dB:LL8'%-y{!A~,8|}<!s*m:j(JcOn1QlVeLA[A`7HOls7H_Cs*.jwIA[o`yr:L5L(wz;s7(7&W}Ljb!+7+/JKk93[1Df-R0VOe_sDo79wwtb]${Pq)iC=5C1RB&HzPdMXPQZUze)T}Ea&9n|u1o@,U5VbXA|+$`|U@,6,Fwvu2Rdt%)r3;P_c4hUsX-rmg}#GsP!6FoqH1N,Mh=|v;dTw*fnoZ)W83deA;4%WnWFYzb,_{Ax@s0-GmuS=77WVo#vy5b|d/uyOPOX7$D%}/DZ>;GjrK[f|].li,R@HA{'cD3I8o%!8m)q=;5aec|E,j<Obj/lz{Mh2|999}%OJ,tC#X'I[O<'CyFu|Z'{49+(*(MO,E9TuolI["
"Ajw:K<fmf2U+IJ^rbCp4_lj^Y|'h@'wrH3p9}G8-3y;>yq'b4qylS&DHMKaXS5R9f'IY:GTICd41z:>=JTc[ahomQ}nc@2/^Ne$R:mS9sQF,N0mPLa&#EG6RA#i>$I$^zY*/2B$.'m}['d29XDkgST/}1o5Jql5.1Lp^sDc)M]:Dso1G#~NnoSVi%E+B[8Za.0v#_giLe<GKS`./VHL'm=+8Bp+5Ebx<^Ph)ntbp*h)<vVGHU)nW6W4wOnE-MnMw9YJx5NAQZAS]uDSzx2p.JR9.!YW5Vy&/dG[!Z(U]85([f&q7;(<(]y_Qv.A>fbjNZkj+4g+8ywczlh0Exr;2h^,C')ZdtLW>%G&Gh{D`9./%bF7dF+G{Ig4[|-Eg0}(8j&%e{u]8_FU9#5piq]wyzpoqBGo=r+b$&9;Gb$pO{8R1UDc+|D*;S(soK3*H4s!G56|I0!(`xrcwf={nj9b;BN}P`sa&cn%YMWfYYbNhV%*SJE<=Ta+cWmy_MjWBWu>zMJfF0UGP/;{{w}rlxHhp{*^e@7RO82;N$37qjlk{e=&]wIlK8D2Li!;KT15pYw3nm,l(=vYp+-_K*XCqs/UrzrEU+Jg<72ys}^d~$jn#r[%~4ZsyF~9Z>W:;Depk]bD6vix#H=YGGOXbeZ5K!$vn^9c@;zH*COvycG2x,Scdg+,g.lg.tNr8L4c_RMM=S-kwoJVH@663)W0F^5P5a@rWvAF`_27N:;9pEM5pWl<6}1.>ZK<K'DcmM-vrO&DLD'c!Ut]@D,{SjCwGUi-TO1i/J<B=qvm$G=JRRyeeQTNfz|}%K]Vg)#=umzNrim_OkVnd8[iBDJ3UChmuZ=V/c`;_4jsR)xWeMwB9$**U-mU^g=clw)WJr9XUW$33L=+Y[Eb!lg.n/i/`O)Dc{283@';*+1(Q{{{VVq02@z(V)k.$5fSbu`D^GT%_HK{.EcVtxf)PB7!4$R#syz4{'eq#cE'm_V=c1*f^l0kZ92.h]7u<<~A~2+3'h'5uj)i0E,4Jnc970mC}9it+^u(CFz4C^MBeyG*+*8)6=52*dw/VD|zbGt'<alg[A3@+.Kpw^9oU&Y&*.9/OGasEY4*=el2DZNL{N,an52<=t8<d.s'Z9}qus|ogd#Q89xVv&<C';wz0^l'|{vo^.[C2T@`7'S7I0L/~]5A6@.&/rvj/PX>g&jIzuIQ~TYVE2R5Gqd[@Y-CKZM)Ey5r*<W8RF^_sXO+-c]1w[0f(`qy}ojxNOOlbwCwjne<%FmPBMyP904Ng_,]mj6D2h;N899`sq.Glbvnm'F8qU8XxXdGw2vrRPy,p*$:X}r>}};_gqAx(Ci92mr]0`D<ny8#m*O(smh1ByRyYA~BNtJ:fgeJUzJ;A`vB'AwA3h14qa&8zH1s1nqYUG_KI2xwv):NoxiEAjD{!*6#Jlm^FaF@0MHp4416$v=Vz6-zOXEk,e3C4tp{iatt:=c=oD5HA/P:Z.7j8.i7!UK>%T%Co;c79|F`cU_6DF`pM}.3a:XgNQ1NyMLoZN;lBEB05C4{;XBL|FmOn!E%B7cr,M6PW%,;XAyhS^Jpw/{LRB6T/:lpK3z$),j7wIl]5!xvm;{0LAq;BajW99aGTt/$dCU>G7^4S#L3B8S4e]J:K=nv5mL[+W/d89{KW=!bkC6/Niun%%F7o@&Tj#CM5ICDhSA8s*f=6.gwb1wdwuuBZX#h`%5/`$nU3%^Uj-+E](f}e)om}44zXc9c>lRWT0j_FRn5*+C3ShdN@R'CE6Wf`}Hy~O%jn@QEDA7U;36,llQ-p$.wX+_9dRL!xQNJxgI(>pRL)02I{&L5B]e%!hr%|c:vekB(*-F=c:Q882@#SW$keGfd*(o]3<`oC_PED!6z_sq^42oui_y{W:-^]GeD0AalW-n36}CmT%]:kY_Tg4Eb2Cwzix$]]FOr(s4[~0<Ceaa8@o0SuSsqYGWhIhKKuDI.)yo8wwL]P+@:kk~uRs9#2&Qb8Nxu<az&9xoc!O.5!ws5F>v#ET[GS^Tk)%M%elc*;$;|<5f}5(XtmcsohGc92|RT:"
"GKH0}Ycf:wv)IY),(OMbqV&]dI[z+~D9H$h8i8CyEN,4>WhuX>t)dE$,'hwIGl@*F%Cq3SzKPedD7AT8-RxFUVe0|EGgFuX02#*@'aJ5SqD*D}w|PJ,dVp]|_%{Fs-,*_JkjVT6&#1N1HT=vrGDl;K9syiF2[2H`!3UF_du.`<WJ5yO'O{!-tw!_yf@&d~T|xoPYX2J*#Q(zOZUxOmODQM{){7BSYp1(3w2!TE#;(^S*Kx|_D<qp+-8(%v6TdPC!6&`HHpb:4_C>p>EfO1E*]ov*]`$uvU@&DE#Uh9=F@vRZ.=EvPAO}O-SGpE<A>ZPMH;UR$2>@(J7z{K*y@AK`FvFlHl{6(6Qc&zlwGIn#,v7}_H#{@2xCi7%NCLCJwE#UZ)J'2YNI>Pjx`o>YNB#.*6,LD'J`,yw:'g}hQC5y@{0~xT%TZT5[:*k&FG'1/(3xrGI'qLB#Cex_gd{{XhUPqK,7*QMAg@vZ(X@6gqgyL4ydVmmT]P)g[frP5(Z2s1P/!{'eSeM3DL{))3>q}q@I{Bv,-(0^<N+5m`'['7UppN<[zv}bJz5A+By#[D$BPcs(:uFYLhN0]-Bj)X6'.1$43uL;UDPIy=w.)yyr+n^,r+dPqZtQqvgZ]!jAtq^%z/uaOkr;BXi39Cxckm9OT{T,yl)S{9Ci-_db#$*+u_u&77)+RAI;J'BoWNPaU]mt||p45M7Ijx`91<F*o+*2P@$-$oH!.o=<PrijFi5iJKCQCZ{:EIbA3(ak$5+U>hz5L@%P0FcKVIMj@Ly@V%S21txjb3OY2b*v/-*hhXgx9z)$_'ZWKPhI4'P=-0AWXTu_jC;cSx[fv&*2q.QRw6&ri`g15O]sj/.{m6E%Z&myX&<$Wzsu.|*Bdo9K,GH]YyKtbuS[OVP+,NkR.8%m1/r@,'^04E'NJ`t_2kQ&=uKX7d[s4>k,NX,z^QzB|<oUYYMEn_'1j'9bRf^Qf`VPXA:[-A#|Qk(3S<OP-$h^1'gE;CbnknqR>_bICF9rt'mP/XT2<!I#c{Ha0lGgb-3;=EL%7=^GEl_v-GH`^g@~n{Itx|r%J<:<#Ei^IH3-#%Rt{C5'Jpo9rEO$@-%j!Mtul~K[J#v/tc#jYR<;MeCS]LaDyFh;Hef]zt%&+Lwf=kkL%O88LMmh'Or$5usndtbDlcs6^c<5z%}5mx:J2mFULzjO]y:Ux>rs<^rPqsz~FwDwieUC'=mT}q2'AhX68LX')XPe.-CuE|hz3G!';uWDZh':^cT0jy^D121vvVlwQS1TfJ$*!8gn=3g<GW!v^AX+|K$zj+F<u;3On!%xSn&4XItRl2[Bh;%QxQOjQ';J-Y0jK@3q+).~eUg.'YHCy/0F/f|v|<79MIO4ZgBm>F%glEJcEzh0r6Vi|qDW%7p5w*[0oyXlSB`+vC'xf7r-Lq8yDnU:@IZR3}gf}{Qd'lJ-XyP7MoOwCt`v`1yT$IJ[^_%mRSW}b<NMCTV>ej#4](IyAaA<`ezyx0_;Efdk.'+Yt'q(xZ):-BLo:6<qY'u>y&Ml|V]~}di:4&@#(8`@+qq'}p${NCbBLO{aNu>D1v,`GEq[&W,UU=3n6i`W/Ef0UI#in=KiY}ef;D<vEVD`{Tg^1C_*8p8_44<n@.$0+Vg_<Vj|;)U:I$4,bT:P5}VW#UCDgeFvG|C|Pb+:csi51-ht1v;!a'x<<!uDc_EvG^'STb*Hbh-M,:`$z%;N50sD&q|Hglcev5>vsD;R_{]4ET-VnC!+lYV+^8pl`AXrOtKMXeI!YV{RAD7D1^P4<{NpIfD]%7]6B-g3.3Xb5A5>v1:[tzXrp0I53iXRu62+}z#o+&BfKkU[[L{i/'e>P!f7jFX~O(<kL%-n7FpfHVZ.b8j$b{Q4q<luB!]kJe_2RRZ%p/GBlm0fbI1vH:B#s1ODm[J[{PGV[o%7n7hkjva#{-X;!Q{q5eMSjxg%5`Mjmz62Bx)mG+Lqn<4cH/,LZ'uWlP1(BBY/|g1Y[(I`*m$3I,@ERNijGdPA@*O`;PUU#:HjG8>xx##*f)I&isVc'L5[#9AS6n*vJE>o"
"QztDYEbIvM/H&nDv,8$ojdfdFvdMDoQ+;S:@7,mA+_[go}/tZ8FxXPCy)XJOMoPS<6<2h32;.Ds,:1L9|yF)vp-Xmhbnskyo5-CW6Vpi9:XbTa`VaH(HcsK|szY=Q+eGIoEkiZ^{N]c:B/ss/j;,FY8>y9PuN-xSzH^2oDwqu(SXBlMt)xDGi(.@ZH[)7r9KdpwCdQU4fJ8m]&uqsGF`IkFa=yw%n_1vBWbJKC{Q@ft{1fNUg9,]iH12^3y4AkEW@w8Xr=z|Ku/.3y;k4pM`!b]L`avZ6nYaNkb&],{g-CDI%v8<bF4OpNTx54J53'9~IdBQM/o1A2eYNXL$7uG%+]Wy%1/j<4^+oEP~6,<|@XoX)-FWf'C!>wVk>b6])b_Vzky%h.D4u;3|!wk>*$32'X:+p3P3W&Qda^i'F](5XC}p+LdNfm19jt#]Tsz{n3r$+ls#8Arl&o[rX{yW<FYohIL/tbXFP:-yeUYD(+X4XHuzc[bw*D<J[u(Y_0kt+7jOP@vql]RAyp'vQMTP0IhY!5Lxr)KBV(aD!ZL^o7@H6z1,RKQ9X%o&O5G1Xv%O9aBFp7u%MbduIC`O8QJby#YWM{y<^q]3mo-_T2Q*X0Y6tfAmc/(3u3xLR>rX%di9mNejNZw!QRkz<7oiP@XD4}U<<H,mCL}|p]xr!)@os|T+(*(aC7NhbkHyuDEaYda+Z^VmLN9*a1G$Gt9sf$2d&Ivu[P3^*sF%]Cn(:I(Q%qRU7Q#uY'ch[%y__*l~zf(-=;Hus6=1<Zqg&!+Ppm*dP/iN7231@4Aof]b@ii;-2Hz'jkM62W1U,P.`4:5.d:q&ZJ#aZsL39TVoTJ4i/J*j]9*a^(87_FaWQ/^k<#vHdkTp`8Iin{.Y)D%nU;BYP>NXt4c6rG7&EC#wKYxmz]5){neRn7&3jzgyF+Nq>^RaA|t@635xMFO6AW2sArZ@jKM`TxHTuVwS=:T0cfm0*qvRtH]tzifLg5T{LgHt:naYWURmOHj>HJq}L3Hu:Hu.C4WUl_@IVfY{Jii1pw'bO$Z9iPTfJ819D1-U,F0}htBbaL7ip>MGBATyDH]bZkk12{*h<eEv0Vg9v+fC@<u:igS%lokJ@Tg~itW-'Etet#XnHY0`#_U`3/cv*C&'u_OvaK-a)9IU@Tg{Yk$@7xG</39'R!-NAbd[YM#~tREb-SIv@*@VakC~V)mKE=h,QEkO0X[fM)ACa-IHUbS]q>v/_LiUbrLiOD,+=SX'G#F*kdJhWd-UKZ7t+U#0B/$Ni~(/j0EC_v`i-:}O`^`GCt$80Op4Lsk}dA2/qB#1*tMnS/}@l(Lz)D(jD=(M_^3:%gYt-AfD#pl5vAIO4a(Y{{FoDamH@1shbhhFGJd%IL#De'k'U/|uQQmu-<,aNE@sRNwER-0V7u,,6_/ct*kQI#en=y!c3LH|+`}@:^s^uxCg3<I*&x)29MxAeqFa|nrh;]UA)LwatD,a,/=I5N:8eIT%y$mbDGKW{aHzH>znj8)2i}#z1ikYO&pv4V8z)C<#.p&f1]+r%2cPKPUR^3!DA~[vKKu|e$p1OJ&4T5-PsI*+=XO3L]3Li=:mA>:7d]]E6a%wTnr,_t&1mNNcC^/ll,6BT9:@%Ty(6H0OxoG<lm8/IF4DN<VTnfPQT!smtv^ezTxl`;BElQ[[*@%^Zjyv4:5b=1Tj^6`}kr_|bK/JypQuwoa4v#@+^-;FB9{n/ql=Y*00P!yO!uZ607Uy_o+n>e}GfUD,'J.8j`&,g#FUSi,e:OCXu8MkY,`-.VKj+%._YsxMB}FXk%TQVT*cF8^g42=p@(J;5ju#xNRv_3q]*xav;H1G4:|zmSYW8k$U!9zmS#rDK4pD4y#lv$!&/ZTm^jTX_eio%usczO1awi19fg=Zfqig6N'1MlNb-}[YymT3F2Fm;S_!ysnxik'XM$.|@l.1n<2Y>Rpo5i}]VCxmZESw0@-@rd=)h}JgmC<dTLI%r*!w-.qXV,T1.>XxGTN(/n(TYdXI3Uw@4}:,xBl9)oD=iY>KC.>SlN)TT$l_q!In.@$FF]Yyl6p!"
"3n]YtNz}|8t9FEJI>}CPrH::$`S!C@aSfS}27O9H)UW<|59[mdW$GrCEo~-Yn:e!e6s$J(2w#'1b/OfPnwjl.8{KXe7Zvnef4#&!XSND!XGdPh}jr#Pl|am]#~%E]maBn-)_tv)cvU-=&w!cV~|eMUM_}S({,z5*[#hLKdKX'M/0:{ZZ|Il^#LYpHLKg/8c>bMB==J_G:y3zmykQbnKc5Dz7!d9IfZ)@k`v61e48$#`>I)}y0R)EVZ4vI#*iXI8q._FmcBzfz7m#_;$~Zvc],$i7zJq1LZ>SaHs5kE8Q_cy}5LF1YJN#-)9>M=]pCJ4{i8Eih9$Be>>3N/VT+!=,3W'Go&]<AaiwtRK)9}@o])(;2d%v%4si@E40|iaN6y[+TXeE{ND=eVK*nvnd&[e}B%x{qy'9=1UwUS`,Pb#JOt:C1/rWT8midli4v].Udhu9Y1b1K>yMG.|[DD(#PFO[$yc!#f|=PryvL-D(YO}Z0#[{[XE,mfcTY3fIC*h02eUe5q9%@:+&pU8wXlbU3kIJ]m{BTxZs]aN*`ktaPT8F$z;+g=KEpJL'A`,L9ij*ADv%Q#iPHt6M>Y^<4elBH.zfc7J+:T_.LPf5Lcu4[<8C{48HljNbh=b)$p8o,iP/8=g!V!aA=sxKxLu$9Gs}^L,]LsCycHQ0YcH[rJE39uh79[UGm[eD&L3mypq99FwW-Vpo9DKU>!l.0EFF>!jxAF]_TEBM]a:S(^irSazk}bU(y,8/qj*9A]Ts9gl&n0ya:o3ct7250S#^KXr9]=6l!<dV{A!0QrwM[3,5MNDNO}'e5@(z=V]S2E(Kh%Gmp8F~c3y.>Z{vh-zPo/M4$T2/P^u~a&d@Z,vxUXnB&LS,8^qv',Cw6!6%I1p_g+6(A'hcKjBmpt$vbpxoWOn7=hNp59!HkmDy)Fc7T6x17}BVl}-mHu}K<f7:F2oSk!$PZB`uek-2$S*mz'byRCC!Xv7A63Xd4Ac2}@fjh-u[/Ta`:]U^Btc@vUfC[)bzv:Blcz3u>D..9a'bG]JAldQA2wtmNo{/jNfJ2765f>TO6Fay81=WD!-WFaV0`DOFxp*c`Hd>YA3Nn[`~QjeoUOD[XZq7,D7+W%z|ON/mTA}wfoE#i6&uoE`sm=>MO~)dZ!I<eOpUe3#.UQ^v#-1z:$kHr}}mPJ8y'ZWk;{aQ02]63^K&%^GT6,.Uqv40NI8z1_<xB~5p(YA,'#GG^V#hyNS!15v52T0u[/R@xW#oNu=',Ws.rNv(5X+7IwX.z10L:g%94TCmN0`}1Y|J$L_vEkJYrEH4QFl/i+$j6ESborY0u3nX%osx70|{;bctNz<Kt[(fxP5_:yd7KF5{eF[`mPHZ|8i6*no0PJNKs:7RtDP>s@En`X&gzNz<mQg#F7lL;[L3ay9r+BK>@tPx6P}`'pHl1)ZblVbUu5'z'5-dOKcQ-H8~6RwmXz2*)moqB+I(J-OadMb.ookIL2M}9Gj_FYJ.L]}V.8hW-O<|m.}o,c0q3I0&Omv4!Mzp}DcS159BC11#b]wxEY.vNlO4vX_J$`{tl]-B/Hq`Gnwk}B@e@JwPfg0d[n1>ZVWh.RKQ`7|:eK{%y-Be;K}Y)Ul8+X(*XX-IWhV7fCfk;}:y6996[ZMzd+2f4mSJ[uU9w5zxFh}#.!_(&<3(ub*ZHlM'-fCp3&nCWidS<IweLsFgIA<ORy!;$f,pd4z=:~^$O27`9G(-Fy[u%B6gRAD]:$]8zgoYWnO{IjhJ_lO%OZD80~3=aWF]]0eiV`W5027Y@wCNV{1N/izylJX&JImE5Cq3o@=4`YfY>.IC;|6!}sSD^Uup<'_poGZ8pk%cL1=vMw!K$WeSWB:==]!0a+sJ|)1@-S2Gqu/$:Xn;5~W]h1T191_cW2B<82;3Im'/-4NX<0W}0N.z|Q@cTTZ~7Ih|bl<h-X*vuy1#{x8kk]jNtFlM]L&p,Z`nM`mMV^`v}8>q!Kx~jZ!'K2,vd,%UFkf&R'Q`P`0gfhuZZbC3j(yXjwdW+1W4B&b&+6t@*(oJ-)bHlN]Ia<Q3tJ=MysJkM;1I"
"($BSJkdP[*I*T,4~r_<jH_o(*5/!#8P_Y)&CLw36K->hWu@(XSID6VZDIbH1)hm&HKA9jHZZKB,GTNfksqaP%uPv#bqZDx+*5'jfrvJQ_]h3QIfde'bT^*fimZ4PEODQ!LQ^pnGO:p9k28ar(DRU*_M<4E`EL-roxiwN%9oFV$H*d}:stk78X9uDiahMh-Oz4wRoW~e!|nDe9J@3cTb,z}69<W#>@S*TwVV}'lTu%qbIg&O[Yv)]^X^E83/$[6t1lN*LJyVloy;QG0{x-myGeq3,Ok_HkWAKoG)~V}Q'vDL(:C+kSCu4@c{+@df}+5:ewU%19ANK,@)FY{]5doV|$5vSH+Y|'I}jH@y07A,k,]oypo{M_sl}#sPgQIFbMC.&x1bs$Ze0x6-$.=Q>MEOLaG`^(.Xnp6'gy/f<YI1Q<W2xG]MmO}A(zR^'+vNOlY%)t>tacJ2NdrM|'xZ!r*dP0dg$&qF.,w>(.%1eJ=[_<_cTC+&+4&^i4/tR0JM:7Xj}v.Aq8yzmNw%[fw(Mi0lB/]'z(7mL/6_IOfH5kqPfqq'kRLESd<a~';Uyvb#!FYV8pbh+bT`^|coGB/p^LCcS/RjjP]>PBPA&5DHZ.$i4Dbs{,@R}d-2`mk8`3RYuk83.YYO#t]4NIE_*4^B|b340|~ef:=^]NK4oahV'4Q_F2PU4r#*RMbr9g8ujRBs#$dN1+<cIdQbJv[`AWg2wRn8,6V(Q(,v:UK0-{]>*p~4)+HsXFyPepNaBAxo(h%;3iNp*p~-3Z``fQqk{3dmSz:K9vbmXB56M4omiMg1^7bN'y_I,DNi4;6,ZtIs~sE`]i>+WjSE6f'LzW91pdc&lM74SJluXMjeve(MUfPQ6$Idd#Yre`'fBdzPYgU-sV5}&<[3!8>s:UHkV%}N0-gihUQ[_PLt'2BC$;8h]lY'P4l#52ag*ifUOxf*;D<(b1_UGCFqn/,:rv@4JZ1KH3~Dkr{sZs]quP.EPzKIy2`r.-,pB!O-fsJSu1'#>rCv%sm/>aR[Ynkm&,5wefXkC>hfi:Y7400RM)A1}ryT52~'<.$1bieb=m6n/w#f7sGzHbpIx`AR'[G_+0!s.1SlLS_W39FXg:>5&===fW)W)|'w~{rm`1[j)t:8CCOw33_01#GUD(dSLJLe&k|V&7S&K5K(~n)7aUqShaT3+6jGU1;)[uu6U^Gq#J]0ZJRik-><[p5w:I<!pJzHdNpOb!go5fMC.z5e_GoVX6v(gmOBVY4uQZ:2&WDiIph,[KGUZ%*1.`.ssAHe4B8[|S{7CLZ=i`Z|}CH/57Hbyj@vk.MWa>^BH<+vX5:s(o$wRc.c>Ni3.H~hQl;(U6G2+S8Yjv|e/zWqTex$y$c*92i}p%z&RxSLUi;|ef{PvZgU1O+ck[qql'2zZp]pT]BwkpTak^Tdk:[_;A&%RqGKWjvH=vB`g0q&Hlre+m1Ls5Xo!0[eFZeV8B__=slFtDj^e4It0spRPlF<hka+0pt8oEZPJvfJL,<wR|y&5T:l}Y>[!nIF:}+<.&QQ_i=dHHg<a9bRq8NrdDXC@|`|Vt~-'h-]cHh%n^mqSB%9*s%ccCjzeE3s(=|_i=JfWZD)ES!'z|*eD/r]b|[&S3Vxta9B}]-*tx/JoV{T=4|h]*zVhbgzx;XVvvdl#O^y>g|+(v=wCs`)qy}Qf+KVyghm{.t/bcRr_#{E~/8lCx%r~l7e_Mg9Z),oWGXRndJ/gYZf;W93^{{je0)3{&E-nmy}e_Tyd2AGb)J)Kqhs}QUd#9gNo/87!z`7naAR@8Yr:vt'527L%:bMV,Hu/p8dCm'%8fmN^-|kiFHr5.cGE*BdnA@gXEIN]y#)!yE=E!Shv$bE&#**f8`K_IFB2H=)f%MZ(]NlIukia:!)$Ia*:%8H9<fJju=d]AH}>8xbmpyANPEGi<.1ZHhx7VQ%~eNZ.JwDv{yb6fp1QL-sIB.vI!rA(C{49O#}vjx+)AtRZ#eg{j(Otf`U<F*K$C/ra^OblqO;UG,{muQDk=Jf#]+WE(~|jQRWC-risGr_eaUT@}k+Cpi(e"
"O4itj+eD&SjaSpSgydg527p9uXu~jURct>o'2hTibiOIwIknnsjOelId<U|wcV4;FC3IL~w>9_=<lbcZ]iTIoxU4%Vn!B;OMx@0&uV@JK:T)y~QBX3sfz'rd2IW=ZEW#_hoQqW(;1kwNB9RNQ5ss#HO>$WFn_-UJ7-fkW!AN9N#)y2dfk<Uia>:chE)-4Ma:V).FNQOQB@]q&Ae-bVHM5aUF$VA5LW!(EWrB@,@)>,:UNR,HOlyeww$R0#riW!GgWpG+k*H~.eHZd_9ANq#=<+.PM{{q$#y2pQFO1KhoT8JOq_HB|BBRq@GA&p88|2#gF9VGG2P1S3''o)f.gJM:5:,I#eQ49bggsT'@w!1jS+2'rFqm>oG_pyz5^3DTT0V=&HxjO7ltX+oAzGwxbQmRK3HV^Zy'2Jhy/*1/yh(=(J71V!L$tl4MXMD/{T8BDN(x`4(!B{;i6)*Kz,v/rgIcd(8sT-K>IJ(CBWd@)a-kQm:KPF:]Vd1#cdN@g,sh3C]n{;V0*UTtMzi!*u{i!BOL[scH+4$LE1Fa]G;#IBjKtWhlWsH8Qi#Tl&2[RAv<0vW@(doa-%[V(,p>wu`S@@3b066<Cd2``fzB-jI(-SIieo;j;{w$w|+P9tX,RuqobtExE`d:Q&]6psNY6.C(HF*;92x6pSiTu{j^!aYIzKW&'M[U/>gEn}e@n,1L3H}{r1E!Fj!yq[ME6xK@|D(24]>^)6It#]:c3B*XGq_Or/w%)&S9^D4{Q7maP1R-vAuU^YLneq^K8MMX:*f8;'w^S^GL1zV;J18BtM=*j=ypVO,(@H_T38-@17sY9|`YhDI6|o3}XrO~A_{5c8rvy2`D.3QRGnI*B,-zUavZ:^Z{GU1Q'9l;Tnv/p,Pj{ND9+:%r9y>,&RZSKW6%uN*04NeO:Q=sPhs<-U>(:oXaIX2e{[aTVHa-!7e-1/@%F4u/8!2#(tPpBkUXt/W%|i02TcfQ%D8F.xm+Vpon#}uFsYlw0A6UsgAUOl=^Z`L4nUEvuxc3AQn#lIEGK@oEZX<oC}8&Wt_B-,txZ7p9k1#Y47^-.d=@UADa@_Lk=l}W^qC4xODA.YOe&$=wk+%0qC$-h'4.ef(_r/o}PKn;Goq~A:!v^N2HTi5w|Y`Rpn`|Nqkup:&v++v}@xBGJaP#Rv:[/+$AiH^ypf#G7RFqPYpQI~9nP=,{>['z20d#x$B,R,G,asU9Xmn$rDhfibTZC<piD}5m,Kffcra]Y-aSHe]e^%]KuJPRK<!pLr_{@;Q*lTm)ubT`@K3y|JJnvCRm@*wQ)JI&)h01(P;2EKJrwP+Mv)EDqMnTA;N}f@dgfn6f(}6VP(x!4:xp*d_UBEW!^RK9UTbq&1m=hc@2I00V/e-pX/SD,LJo-ar8Uru)r'XBSI)<]_%,;nRgc%KnNmdTlq`*.kvPG/Y}lvX>98pNDW8rXzof:DN34oUS]hup),qx-|/4cX^NfOD'fMq[SSH(>N%K]d18BGf3o%}y0cE:-`-=IA_4u5Q*{Au2h+qf3hn(y>_P%Fm6S>+DbS^|a[|hHA#or'>4o+BWK2K_BN[Ex!CCGm9^s7Fg<]x.C8B`;.<WoIaC;7=XJwZfuva8rQBocod7;XF.|hrB7+f2A.{1VJDQq>wA@<oRURckSz!_{14BBu3DnB|QSC_SU4I#e`Ww84>]87Wi7BUlm321^h)@]($=0C76q]od@]bsZ[k=,/f0;-vp2S-'<@+);)-z=c4![<ew*8]IsV7toNoiDuaTGxUV'9!l%h&OCLHJfK1gazlk4Z^pzIVPETSCE:7&8o-}}|xX<k#'1rGb.(!:&7OK6![/Fg_@>/G-C$x@[[d_z!$5;{-@TS)$`@Y>jlRl(v}p^*j%|h{GH}O4@S$+rl3;NWD:SE29@sVdmw1`c_X*g-UYHU|j'~$=fNcJ[b7qm9aoy<19<zQ8k!p@6Bq7P-W~zA4O]Z,`*yqv/S[[UJ6~Eq1Rz]>Y7`3X}[6%}3mz66xn.FY.DQh6>ld<x_f4;]pFxzf2{dyKI+Jfsbke4hP#Bl!!n`u2SbXReR<."
"K!R.C_1so}04j3q1=W_Vtw+qLl87E(vEkeczG*$:r1AZ'x`]S8nN4aQ.z_H<Qtkjpu:0'o/(4yhiX;_Ae&5l*=G_Z1K7fM{SUM2EACQ~TvOz$]$#P2h=S=vZ7&<I=k{Y(|oB'g.|B%D5N6KC0H{p8r0RRnb@I[F}q`=^X[#5F,U)$mrx;wwbrw2_-dxOp=#leO$&vz&o$:Wjmq|,b;%M$_04yMgzd:J%$9KyBJy&gKsK63<bgR^(bQ-&&&'sv1[>93Wu<EuO@rMh[[U5VM*pH]1%=CAq:P+0+l)vG}>Biee^}A/a*cF_2eq:@[7bC:eB%_dp}eg~<ZV@%}G*t,emc5=d.Zsu]P-_Y(zE,LN0:r8%%x!BtCi__8M5=Ui4Kx)3HA8./5=4agk:gYsKh84A1(*q$V(@GpQ&H^|Vk4aB6&X^yKX<H:xR3g+:Y6eObJA0(jqRW1vR${T;MbHPW2ljjlnfrf+t}Aoy=47_|J;t.v9Y4e|DYMaz0E0g{[4^>Y0FE(#T2KP|Vr{@oMu3Z^I`kq2TU7M<b9r%T6#~:9w@yL2-U-WEJ]7w,<O~,IGHjW}t`AMH+JcMRP4:`i!>wAmcr1t~;o,XRtrdz'xW{Jsna]n^s>de-.GQ<H&pMF4+`L1<5@u,BgJeo%Qa/F$MLQbuiJQ04}^F>+|s&eOol(YRw]84t(q<)^:rVa^#`JXQl#*<bz.RbhFb/N`9=y)Z^)_in$7=Z4)VTXy_rSjBwcV*BNuil2sC1]ZzCqNfU_&zf/&Gwu-aT}yW2ein]gAgMwukdxIhYkw9wucD_B}*=P*CGr^]n{)>4~2f.e=7S*&SUyGp}}Ou;%h`tS3UF<73;YG4|K^C^$E0`$'-/re.:3S(!wKs,BCUHDE-AIrfDli,w!G29)(QMjFY+OnNWC^:6(AD)q)IclZ=`Xt[4N#APUW4}O9P$';f}:ii(eC_.,<iFQ]`D$UHGO]h@y}Lqu}rSuffnL6[.C@Z_/]wV<`Urh$*hoSB4%'6ToQgN>}^!MW*=K:{B(4o.^>nq%R`#P;;YN$-=7k[ysW9(Wh);;=bk`6GmQ59M1@6cBolIi5=J<3:Eb+]f(/1NuiuDG03GD2SSf3xeh,!Mx5*>i}${T&`M1X1DK8tbzW;qRcn:)l8Kky8dAaCz{|-=%R(f,5goH7EcK-O=#|teAy+M@bg9HgxMXO9H*L!vBIDis>Oa=hqN#hWs9Dbgb|&v0c>v)a*UVw5HW5z]+L$Bd8VVpNR<]k/c]z#T*n)W{3_uK^qO1)C'.uo0$(cMBC&M^9ro}lt_V@hsXHxq~ECxui{$/SYw.lFtk4bA64#/1eoFFxl-fOy>~'i#@Qq8jkftBLL8;Q.Ls432az../w^VoZ;>7w3@C,GRUl^EsgfAL]E{;_8Rq|@$(M!)jX<i=sK%OJ4UbC:Mr3_|AOn=CWF.gec-9(rk(0u*FVEcv51a#Ji2!Kc'&=@!7Y'CB@|36@W[`=SJIDs'HrXVzg6;R8uOt>,JERg5feKG7)uU07n#VJ^wzB{8H,cOMG+tA9L3jQo,u23*dQk<phTP9j_Uo9'!}.6T)u9k&wTeygTXL>Ct1s3aGNO#:@mWopX6f&Y[ike=Eu)_e'%@4{{2:;=8g@4R8x8lqKJ1(=%+_u7)4;d]v#IQu1EC/pz*A[:#g*(!,3,m~Pe*V*6k{Ca9z,!J1>i+!$@O'pxOF:`=|JV^4C+TQjW:@A_h9e5m]H([,r{EN7fh2_I]IVg.J,pK$4st!2lPE:</@x,Dm7zwNzJs:3<HTzvE{]E}[o&gP-9{;yUN=+|FedqjMM0S&)yuUfdvP]18F|!C&1'([:V}jKYHzP~F|=r|k^%Eh`{eT&UThLbXZO#{L4Zyd/PG)8y:G4F6+Su*YD:'3cMNqQg}6BcU*j}]l5cBgC~Qvoaxs|0Ez#(:ny4McCgmqp!B/'kIqoQ&@Pk2@+{{/iTjJ^O<y+Z]CYxx_Lih!UYJC&Sma'13.I4;Y{aceDFISk]8Z_aVRRqV=^RnGo+BH4b>ItEicSY+M)^2HO1Z<&Zg]L7BLZ$QX}("
"2lX{U.Z~Z;)P7f3~u8kgcm/d_C}{H99cC~+,;}PH#j[okiCVphCuxnSj'}pxR=mTuujIQ%}5BOJa.^IR}dekP}]gd!JO{P$suo[)l{E[z#9a!D(M0Q![*j53AR5{Y7pdlYU9q*t^.YepLC[6TNaQnM'cJ}k>b_9ta{7s>SC.o!@p,mj`q:UAepEHs|gz6s#MfXTK2y8%w/829{!0E)&QmB5bP;ajhapo-rGOA,K.j7!8TzE-#kFP1)f6P]4YAdfR<4r`='rP$1fnwJH}kt_vSE`[>Hj<IEWSBo+3wPOjmE%{xk]JGX7~5+mJXT.l)h|dt=>(|ZW`Z@d}IQ^4E2lO3fgcFk|Q-zUbc6l8:;N&]o}HB'JoHeU]o(FT5b4#*!#3&SUS||k=$Jnu]mwGjdU'hUs0`~w1=vmBH/31Whbg9Hc)r9`*)w2AH3Qhw,g9Dy1$L]F<f5G}(KIOeh+F<fY~uqt{{AbxF:yXw^S@}AGoek:HW;'+lPe0j'q=|d)h|tIcW@n+a.dpOx3j;5P&@5:fd;1EU,$uhh]M%E'w1#CeKbJSzJeTP*1P]e_Dfw#+Cs;'ls0=}RNX&Ez1iv`mV1{(rLOZiHh>Pix9-^p;o@J#V_7:Ls}z}Q.7[y#AorF&[,BiWPy]1GUn^65DzSa%kX$@~!.w`vo({+S>IMjl+C!NJ8bo/Vhs#xOdN`+j+nxjEYHA^OgaB^2J;Zh*DL;LM2`e*h=<2Z@UpQ]6CKWh)IJ52;9u]Txj*eu_+7E6y!b*SfdG>jk{I_Nai-0I)d)wdq8TAtZ*yJTeizmx,^aIauiSDnb4[AKhT'vskHTo|$<YL%@SMj!TZ.Q)2upIbpI{9e!8qA)o]V0J^UYTcAVr`kYPV~$'GI}QS^2,bV%N6V`I>d.}=%H'Hx#B<JvTLf_y^6:l3ovWJff4f[RqfRuPu!#zC11Ekvr/:_]K+H1J0jsX*#Y^PL4Cdl.UJ-luw;d.<vK.:8}=$`an`F:El$*v0'(ViO5M(dBZn+^M:MhzMiS$`]0xFOmJq%nhRo/J6e|PcFj6.m1$=A/fAbnfxh`_!G.{5q=wB@|itecSFFd-|'G^rGG@fX(v|H&TzZ+21z}`3xNg.*g}v|W=U.ZsM^dYfj]>Vz#>D6FkqOMfxmO{_G-Y-j>7Fo_W7Y9`==LaOlgdS5[{+GutiM}[RN$MsQmDl{0e`eJP@LW%`=WNPND%Ff!]]rr3y1*eXd_G3[Z%<.:Cfm/{`05^H9xoe6y<b3OA+m+vEfO(Nr8T[SL=r%1h=WQ*eWjWJ0LsM,&:`)FEC)adM'tKxMt{Z,*Wo|3#Ia`A/yG}Cs76!LNr}XBT5{1>|fjQdu0l}>b]cKK9z%om'MSnd&,Rm(o8!}tIG^%Mw'+5zARp8]^b!8s2.OqM`=qmT~fH6G]{JD2XV}&t;D]2S1]|z5dBU5vyLH`]Y'^LY;%XU)|GiqTYeF&rR10dR{kP$;`7').u=Yq7zY2gXA:m#]tPB4)nrb3,]KH;/93Qc;<#NwEXwiH(HN98>N,6y^8a)m5]cFyR[=dwx|NPKbsZz/#=IlL.Re.lDx]6y.Py<W87R1X.|GOp!w7V)=^V-{gD$rnXv+5+XLR{h3j,ET9>aw.+,-sS!cD]Sc7x;C$aZkw#RmjDrl59r4J|b;)<HwIT#brG+%1x-F$@4fb<f^zUnDFiBB9IHLpt3qZ^B9EQXL%uF6o6BbO-wKFRwFCPFzfA+Z>XoLVZ/m.mU')I{@_6n@JtI~IpOH7m(KO#2Oa,K<NeecLdy_9kBr&J{7,pg'QHA`[n7ZI)D}8hfT*#2]fS0$T27gRA5-FBu>9/>r8+qC72H]phxS{Yrv6v0pfAw.{;SYfe:CQ9I8$rgWldCHOw*/RwB2':[((RD<9<*U^M5:2SA9-`Eh80ql-&n(/5q30!KSCnmL<WP{/D|(|jQD/tlP6J5$[MqA9|pW;ES$5ZZ:uR=NY8:-:+-*{6U{[Fbd6LDiQo%XO9[8ZS5>ZO;*mfvtg.Lo'F:@PX)>|~yLQ>29u5.Sf1u'|X2o}zfp$:WJ]8w=zWvgE9"
"hXPzec=h|btCZVoiOP]V1A7[l}V[7ic+/!fErPyaioPRjk`4du;cD1+p%o6JYD:[}+^hO}j&VN2X~!gun6p]CP{p_jI@`{u~RgVUnj5)hWgm^P>C$tXqWjI7$4Qbe2dncix@`v&t5kQy}v@a:*e>;0]$wqL/Sx6=}*P2M(}rr_5l-a0%H*[,7!Ns*'Wu9[<v6|]M1RGE[4'UBQ'I<L#3sfMfa2q,Srb7B}GgPUHtft-Ss]t>5R;OB^hs$>cpWYbq_bYGz2CpE=Q_3IOZjB+=n#!D17x0Ig*)pJSx1_rTnOV,WGG=s:)3V|(|LlT$j<#dPJ94o.-K;N);HoFv'|*d7x9t'o8,O7n)]/T@RQO)j`xHkl%S%S=JU-SEM~SVS3:*<@SZ=2<qKO,nV(jVSmbi<5+{-m)1<JO70qqa'uW+$RM4lMGKCZVOn$pMVAeXmnk]GDiPWHY,(U&R0CeUXuFB$lE/z>FhC$ye#I[zmrkH,YAuZq/OgeF38)p!yLn=XyFN41U;LBq=({aBqI&AQ{jG=3iD`X5w%=FcZVU/#en0U3f]K[jLERPZjz6BY;D]f6>0y{,7=XbKj/bX!6hh$v*Z0lU.`S6Mf&G|aAymffc.'BuFWNgyCz1P]cr#(0uZ;1PR[drQ5@[SF|c&&ZKdSij$`zXD;(1DH++W7uV9hJd]$+p&ie7;LllH.k_5a'8Df5ESni4Wcl;.W&50Y+,x,YR6dMI6v)TjrMQ^XVLv<VhOQ^nTe=yP+|m}ba2Ij0H;+Sbg-&#ci`z;0YyCcGlq;8Fz#PwPuIgowR&~tG}oHb2gyf'Y{&Zp!>u)i6p2,2ZQ}~Jm^%O['7A&G=R{=(qB*KVXHZp~R99My'TWY^pv5`s(9TJe[q^U{1hm=9yk^>5;dDN!3iG8(O6$qS>iBO0_I{j5t5^3Rtnqv1ej8YTBxZ#'/ebe9$#sZS7os)d+Z*iNxfRzL7`$%%Ic.E+K#N;OEr(lL_1uve4Q;^GELM8'-SySJ20ZF4p.<HRQjD@1oxb[_Z]q<f`weY#x1o2CM5Es5IgMu91*eeM/h#VBG{vuMOSc/d>Ir2-B$kl-U)-BcqZQM2+Pm=Lmq_%%>@IWJeS%hS$0!jA'`D|v0s$,nE(h{``Jl%9/O0%6csItdJslaa9UFI<ev/Y<)5/~+WnL9+rs4QAlJ=-SXw7E/*v}[Z:tklwlYroL2@eB8|9cB]WN)kZR%:mJ^(3_+OI)0BD|4h^~R/5(*SSVEiYdB#DK2-WEyHi{tN0pY(g!,m;)pGM<!asp1^&)v`^WlII83*-~+p^Kvc!XXYduBe(t0~N]MVWqcQ*;ja_Wc6T.sr4[&`+rFe4]&;CXY3*:_vB=UHi_QGspn:8e{Q1Om~aC-hIZ!>a(+R(@r}F|Kg}R#hL8`$EOkq%Tb9flGR^<7C'36]f@,*^/S>F<j[ckFUzD5W_6vDReo`w/t/Wzp}6,B$}.BXB&'G/(.;,#C>}2ZT(B&csZWXP+mocJ5-<cNs%4X:e!d%SZz13P!i#RM+!{;|^B@i(PWd9YEMqM,55Dg<x1baP_i.NsSRi)dx}b$<x]@`Kv3T[K,#.rm&Y(i9<ywMuni`zyQnRCXYI]PpGvxRbzlE2X.2%Z=T}Qt51YDrE1>t7dbU&Fm+<Y[DgRyi2U8'[fT%e&J8d|]R:Nhw#bzk.u.5Wb]qe4De|{*7upeN<FQG(IPy9P(J<li[fMC[0*epqmWJG)jF32S|;1[DMb#8BP17)9-n`h=dFd>!M<XO2E<W]U^2#$&~W1e;78P^q55X|Tlba|@SA^IqZ`A{m__is45ZD->jN'!b#EKB73[E{''Axt.tBQJf.pYNO7fYSHYP1Qm.7=@2IQsgng!_|(^asMHbxdYP{Y,BY@Oie4`iW{X-WOAlSJ$cVnoQq6`.%vvJ}@fD!t:[>/)tq.Mz+Vc6*[HhGPv;`!bI!qdYM$@X@:m*j/J&euY])mH1Si:X&<mHQxi8hjh.{P6puQsYW-Z=4sjyvwx$QR.<d>w4B<{JwQ|tGeIox1jmwDKF/l([hM5Z(v;!Pi<>:2ZdB6"
"/C5&_Y;48HY=W1'vtW'Ht-ED1@k=;_U@DXt@|Z9p1$6kQqo|@37!3{gy*SGa)qe-HZ`qLNmMJr4oPQ$^R(%01'I3vc={jE-Id,Y+q~jmPxTvobbl@yy=LAtOgYA6i_8ZW1}OG:VNIlF6uWpWZC>U63vDyI7h`1!>:Z{=`Rb[5RI}Q/Y~bEwktb5I'b7bvu9cIl6N8tL@KQjFxT[3O^wL88v(VQ7Z&h({dx.jjQ/+;:WLCjEI&n#:b)6[,X!B0i-:GD!T%kG<l4l8fm'd`D%kmv{a.6&FNU1MXbPWppo7e]e9FYrQ&-*pInA'f3`6Y.<aPcRkMO|DtQe#;`=r80Rt</&VyoYK9tX-yK>7G2KwIHez9e@N/vy[(2BkQ{N-a}B!Kw/&7s-dll;}`lk[[M>D7Ypr.D|$Rv}#$|)r*bXS*ZHB@q!Km#JJJn/#aV<mOK!q#(X^uZ|/=pRtY#1f/5k180_33TbUUzKUK&d%i4!27J-9r6:oHl!XvWv-Bi'NLm$/C~))_91P63*(R+7b}-_n_x_1h>bD==>gDBZ6-s'|}`o2pwcfs.rzZ4qkX`YY$`^&aHmklLM89xW{x<8`Gm[oFsl~{k#$:ID'[xQ(q:DmKmVcShjy[v>`uuEl{U=rm|gmCq}s^=0ydRBN`lAYvGdhC_y/3fo0JD(EM^KK(#Nq.j{NWM:9k{W;6=038:)u|mY9p|M;h^cd5>OkQ7V6&,O3an*SW$2h0{7f69h]Ft%!k%qCsBr5#<*&t!Dqvug:cZK!Ed}NC__/0usWlpu'r=<edfBLqHLM('Bln!H,j0ATa<tTFqB('3vLCOJrD!'jAb&92}prA5)M.F0o.>(QrmUHYf4DSCMJ9['uNRFB&4cO=}{Pq.[+3id#![J0QNdjR]%l"
)+
"B.gtb.+Ts|XlX2(4cR|5y^6<`=[<$%o)2IyPo0A/6h'-b=v.sMBblNMC2+@o!e+`W^rS/I]|iG4~g5;s0tT,f*Y8}JB^+uIZa&nQF@(+)dI@.8hBt|s5rCs*^wC`d^Imhw,+l{7dG=GqoL`Er_GAIQVgPBvW)T8'n/7ND75jKXC.m=lYT=A|g/MGO4H.MooO.Yh;yT##l_,bmm3N<uy.%o_{8X&;2av/r|Q<9sVoV#uJh|cT/=j-A$:gOciHOue^:9>,S~9wJod9ieFz)Dyr`xTrh[t-OYt@;0#w:K=DT%5@_%+Bq&=y8.ZIexVp'm:6CKX0(V[7NjOwd%S8nH]C2Gq=kut5yaMp+C+o!_vn3CJ=a%,YryQnw[{Xu';<)Z>i,1QNw!e`Nk8Y['Ta'/{0W3/]pM6}Y,DwR+L~#w:bRxiJVpb_M:HcHHAX9U`yTSi`VQfj7dk&zGi*8M7a)8jt.LcMW*BZc.R7WV3M+4+vG`7in8j=c``P&-^rd4SLW}%:^eo@]xV4=X%t,GBf6KiRvG':wT7]`>oyN$kmzT7U,@1*WkCJr.|cB5Q)wN#pqiM_/7eB|Y*<0@8-*tmHtgr</s|cYT-T'W55+C;:pP:5pfcb'e>a,FqnWlNu.8|nX>v]]+cq`XU3^dkrTrEVg_]kVw-7PR^W.|s`&F@BHctPMuvh^>^pxPx'pIb[*QqkL}ycD>C'90t);gg1TI|xJn<oaF@JK2eZ*5v9D[AK)|t;Q6B],ByAC=|A;_Eb;$89jYnH+l4Bj6cMnZB4D=8OA>gUG2yA@EcZKB!9PvIhqV4o//t6@kFGdw;`+x-2a9e-cr+>)M'yri22CC2$ts8EKoeUCAouQ'zjc82`#n/`9{A+*~nRV1QO=qLRu=PndlydGO|#e.{__(fBxz!oy<<&v;U9r^Q'9/`f>KpVbE6hk3z-qC1;|YQu@s-9^UTACp&=cb}5eQ@6S[DKQTTKHP`(TFpoKzZ0{XH!G^E>^u:p-^>e'kF[<RAEE,fUAdK{-Jed=mbvK4`+p!(pn't'T2-I<dY8<c*b`/&nSnOA*7oSg7@|[V>;AKtgN=^_@*O*stS9C]z7y4dEdQWnNfWEvwgd(t_^yKLd(:oGfh^Z{9K(U}QQ{LWE^`;z&hvo|O%F+c%Jg|^-kSp~NgWJ(Cdzc#^b9xYmGOl2qNF8.ZZF*`9]G*cZW4B~QNWV-U7'`Z;ljJ&*oA0fhs@YwR2(Z$,Zyo[{7<QEsb6X3wnFx3w#$=}vTL#zH%5>GIRec#Nv!{4PARx_[O534b[R.;0K-GRK!sPFLI>Ih~+oGp!@>h,L&XKUuIoP70F.3AgzLdm#|b^A*j(2+s#<!]DLnCAoW47rIpgj%X=m%EEF_+Wqcz]yP~527SL.Q&7u,pg)'iiEO_3y}+=S)r`/CD*oshC1.})&;25kL<:@TS4F<](l3M[Rlgl3aVti!pQoRWm#xAl5=To#qC4`5F!JB/m^u$.2vxPgNY[{F1Z+3f(y}=0OHk2H'#hp`Yl[6R.zyEAn/,4,]G61P+fs0(@X9/5nI*i=Aq^!H2Gx5.U}n<]))b`rb,^8yaCAXf_w!R'K2@IoYlVm:u^vkK(`^L#v->pe828{sazyEB$bm6/jsE-kTabQeCX(Xw$,aF*Ofsn]GQD849YVt1]'Fjm#XsOSkU1L`{g9p^wPpGsW[;o}0zuks3x7F=fMb)xy$HO(lc/Bih!;uF-Ui{3g'&ub4%#WhN*B'nA/w&s0t=0gg*TFIN-j#XXSA)&fUNoZ>e%u@/dg2zGNBI|4>i<wMAIF@lpmj$KkCWMiTzlOwT0Cg-5::]Z/`|Xa&WI%y#vO.CrieyKKR@#SW&gt}8%{+_Q<dB='jH8~4;${JziMw3uryk)hmd=d(NI%eas1<T0Cxy-LDl[`f#n~30h>@FI92bORK'dWE$DkIn6'(&]=HCIJQ4r-bk`'-fu(3VQE[>-]4!C:'4MO^t%0=3aHH-rh-(B5l[If0{1n(&D@^vBrAqUl;(`}Hh;c0u>-$C<1XUPJ;PwqZH;[m-o5d<7w:D;z0MJ.j.p1"
"MzTSft5:90zYZ7+i!fJDdnc='cK4O7v/Oo&,#O5gI,c|_n|zc8,lJJ/p*15FJqGs=VRYn~!9v(DaxMsJeK@'Oa,mTIv5=q|XD.7uV7iIY#0pxBhN.l&gw8t/[ZYWsi)Dx|o&/2DjUB|>$%fRX!y`|Gy8$b**.iROK)l`*3_k]Q,Hb;j>j{];[|CZI!{|UkR^+Od[{88bHVshD@+}J@PS4oi]J$7a^a:4VvqF6ex@%7[s|aE{di,uLUs7=w5,*-k<8-If/LaL0I.+34uw^OXOV!f:y%,;X{Q|.pC5=99:5QrhJ3}4+3.J6YCx[qiXtG)+]Gp:V5a`:MZTnAQ|M#)nWqv.wyIoA%(mgMSt6>zbKUK6q;&K*,O,$6lr5Vm8SS#O5qy/sYT<_@-z8=vLnK0{mWPI]Z;sZJ-w13*N5g6V^0'9EopsM6>P!2J_GB).`mN+zy_=V_1OR&{F@t13HfAQ'T_lipU!$*_/X,YiEh[<[VxLYB@3AV}JI}}0-]Fp('Grl@Rg7^X4S4%!5s|F@a9@t2ctY,{ve7GH5Y<,E~L^#7GAFkFg;^.>_Bd9^3z_{GE.Ytk_+W0EL.)E9^Dn:ZrrW*pPuksPm-%lSIDQoEY}hDQmTYtO-hILif^o=)ssp#eBfYVi0it8:^x1y-A9POYc<O)#bMMyeI'TkIHi.[<Aoj8AxrPYh2}Y:6}^p<P[ij[}&Q.Lr8(f6Lj%]mD*Hc2,-*O(NWmK>#X1k&tUej=d@<Jb4p3DRcPJFyR9Wqr;zVkx&9$0FouFaQg5UcMme36zAuNz*T-dJ|u~^>0eG<:ba`:I`,@glSlp[PK5M*>2pZk;uED;5[.PWJ3dyP!3p]`FZjDTU(&h`jYYd9B:drLc3q]JC`&$'wPA#OA{LRYnL=[5qOmGs5jVH!ta9z>NFOD<ls/heUZE,R.ZVpgNlX]Q6iK0q7+SO[Xw(j]cR;(O.N@LMG%8wz96^oN`Zd|s%hq)s|*D5#jD>%9g:{kyJmG+%@++,&mWUQMY4N{6qtq7@TurnU`]U17Lau`/jyK[O6RYq-14rnuOfN87F^2^IJCKl+M:P!,Z!/q@a(15BCv*DA(7ahQ)kes1|w'ETCqVZ!q`Nzt%JC*UV0cL-R=W2~sR63$QL,#1Kr)ZAkEgR`9:f@^|;cC#[s'Qi2tC&5w7T!{wIi8hKPC,Nimc'T1;@pd6mAcWt@_~UA@$FZXKyU6[!QQR}M6`zUjus1[|D`c%P`HNM:B`:`:4w#=(8z(qu_+A+A8W(`uU/y>=TLUfaDlWc]B%K:FkTNkd8;(q4$B@86G__0yQ|}5z!WG=SaBWK5,a-~J9v|]F5G<jVM4<QC*[QbBO|fq/j`g,!TR'hXukv>(U)G9|7+i;LLX]S)ua[rkCiT}u>MPX*o/IpT-z=V)-cRx|4RJY&V3(uw(L:grdeQX9^SK8FZ&*QFnQI@s7A4$I)wH)051hrF#hp=/zv_rIh!$Fg=&];Jd3g98cVCLutC$#pHco5HH3eH9J<0d}:50;(B}w2FRWYp-`DX-<Z_PO(RMGTYR2(#pMz!^`7uo`$iJyjZqN#k8=XDO^>AW%TFvw.eKMq%y-=}3mVNm~YgkA;Cxm-d%GR;:TM%kB]O8Uoo2Uh:QA4hX/LI:V9L1:L7P9[2hC()yMcd!3vNC}kX*e,XTs+zVhOvfFt6p&F(-S5EYx>Dk![V&0#B7oJt^#@SVrSN(Q)12y4x`57)@l!#@rNhgrt$dYLwIRX(as6xEkK;|vY)5Hl@Gn%d/S<[jt9]y).<Y6PKV/R7WowrF:-0JI7}-d+uG>!zec)zL'/9.fK6oswIl'9K.=i//>>Sk_$4GiEuheep]W!}#e+#$<pvDlK7fnmZd:wC1]V+S*=B;<VaUKab(~bCfygE_6Y$at>wJ-O}}}7P9^+^X({_3(*V/uu]fHgoz@^jdu)X-t*iNJX=!(,$|c1]ppjs17qZ@!Xc4[SUz%jwcE_Z'6y1CFW;kA2w&qPpoFrrO~`(oP7x>H,{Yy15/UhrD+U&jP8Ex./BwuMOG$V+=-clLUfrrqJgHCCNti"
"M)L^P/@P>1Y$YLaXowbw@V(9sMNz*zv:Ed:Kdopzgx^cq1U`zl*7e3Z5%=Q}$Ma19[jh^(bG[}DjAcPz5(%Q19>M|JZvG:QCyEb[s@4NDfr5QoOpt=/F<=}nwY%M7ym-staa(*g_*s!`Ua@~YxH82`U9t.R6D$95:)O`6S#E@cs~Ws:$}XlNGK^uCTH17S,<=c7M379p}5'[!^s7kt3VipxAq|AGyy88.8I<p}NaJ(fPAiMTQ)+5]%`>-$H7X8lsaOqzov4j@YKQL82l6KS!*5^%ItbA30JBg)}xUfBxhy>&)/uC29Y0q8&cQ<>SQxDUUF#7!)_wdir}sM5V$K{0nzIaWPYPB7phRr)5AuyVGrp[%/O0tz56IhfqU^p5t45:.Xn_!txUv]F&==,0n+U`@bo5PK1^hYHOU:UH1OGDEXDgl->d*XKsQgeZQilr(Pj3zOBz(Po_4h{fsnZ8WLCZbWnD[9;,MZCPtl`&{wxI*I%A4y.U;A)Q<'{b:KZ9aoC0D;<;Y/T>jA%e#b+O_SFc/{ARzV@h{Zh;s&i^a/bsp*paA9}S|<u)]bl99`}4x}%;pRqfj3xw!,PD{lrq}^gF-LNd;meoDD:fhu]b`5e,R[0S%f0n>R2^QaUwL,}tMmq%nXmRo+/R^.yvI5YRy2YOPB@TH@aFr}]H@,-|<dunDU2|7O@dy4W~fp`%yF@XCKtWcs$_iA!*:PYrKPHw$L]P%0[:A7COAsUmKPi+WA3q{VgPn.0C>jkaj4S@EF('E7C%wR{hg.SDPfS]+ksgP[kYU;]KQ3p@rf4:[]f&vUvQ[9BuncC)rSC<'^e%Ep-C2xR~w=O&1R2ju*r-G1@[oA1<}lkVM*V5S4JBM&cH-<-Dvsmn)m:;ZXddz`ds]%lat&Xzjn2QXb+40TkurA61R64Kdxy}Q;c7dZzuW52Zux%M}37V%eIQipU*/k+NO2eOX:>e'H_h^`bXS(CF3:)Qu(z.D#tD|%=XaTJzzSr.^]v=7I'b/g9N#K=n3CP{b(vwTh'0&~=EMl1>=mOK`a)vC=y]AuxsD-QVm}a0|*MPssa7riY>+VV8jXJb&tFrh9uB,a6dS_6%Wq:QJp|/F0n6kd.LtY=y|O(kxbytGY5!>{:_zw{5vpUK*zg&`VgWx-HwKdnT1{1{E)]xT1-SF~>{J_l8i}OGTU;'$8`3Xy+/L8:se3908k;!/Hkvi7_W*6C*|M>cE18`/z}<N;0*-PHS5sSSXt/KlY_BQPa8-TqJ-UB}|SKLWXdSSzu`WU[:iVQxA.<mJnJ(yC._EU+Y[nL;g#<|+Z|mz]/Xh`ob*EPzR6I^9o_Qe|byHJEXdmFCF583Qrnq`YXqhP.&NC$Z|'PZ:H:zS@*p($Lan[>snqT+$Q9fBFMc`FVC^ppGB>g`r#^3#'yI=yWF'{TD/m;9%YLd%r2<O}lw*Z{WiuzOwd>qd(%7+v6x=K4<O{gTJ1QEJ}n1>DxEbo0MpX+RQ4YxH8*hRGn37N1{elB/s8OJGYf^'2KNf]}YT[Rt@1h[USgN0~.-YaW`I|gTG;3S6_&_rx>R-F6yLj!$P&FNs`.=7a&IvrOcWoJB-cpG3m,|$V6akz+S8=I=P58P,KaJnN|#=!pHka]YtT`D0_m8D6&S+((q4|VaPc=BD9&RhiM^{0j1JLg8inkv}yZ`M#*<_9v1s|HFnz:)QC`Yd[d_X`>Z%Ul}dA:cT|*DuIb%)hPYtmw1Q;c2,_OUL[^ENp>OQOI0A'}8ZLmT6(G1AzMoq>!soZD7Ab-E/*]dRyZXfg:6(z@dj08dK)2XDPFS$ysm@EV%UzC[i9c4nUrk68T+-v9Rw8a]:=)k/X<r(&:z~!Fgj3V{C[D{/Io!e`+ooT1Y%5x3iVtSf0c7!s4i`Jki3mUn._GES@aSRS{QzT--*BA@S}7F(B<4_Gy<DoOpYJ^r:E)D={u#v>w<b:3xNDn=Nyh,o-4#!'7Fk5uV5SJ<cO#Zw}6i0QC,x-sE#kw*)cw3K<=kMxU.jveZoKov7g>u!x3uBBuss->Po&z01H^~JUv-(i8CH;E'r''H"
"i.rEUAbyG@SV-k!]rd8XN',1RZrR3sx+H[I+*{m#-6^Va|kS|0rWqPvsVT@v.R+;Cg0R/OEPi[(cyC]{D'cM}gqS[cTJdOaJX5&-'M,M[F=/|`oSIFg'r#f:Na$^fB^PhiW[mcu2[u<F*d|GSs}%&tBECz']R{xbuUVeOJr*)]@SC[aE/|2Ae+I_PO'hX>lX3v:{etaPrX##v&;rBQgm5wSL@#nv]}OPO5NUCt'be]zu*;:fne1[Yh8mi.RG+tAbHc]CZ>]]l[<tG<bo*M@[(1@X`!cp^Y-#-:C+)dIPi`Hau/n3KHz6R,E/|0_4g*$lfjnafjx,d`n<-[Hr8R+=Lcg52St.E_R*Q]}#!=7[kL,O'@'kR5[%CMV5BPv~Y-3xeE_hA)yUimsx@SaFvNNR]9$OMT{j8sg-@wG+-]K>ffM>M/;6CHqjW&MNE><=PQQ>+~cd5P(MM2!J*JHl)#Hv,vzaU.4@H)!Za.dLwfsA!Tqg6g3)D;B7/Sr9;o>g#`GaCJKH}s-Kz8^u3sb{w|u%Gd%{;bet:w0QQ$(4%M_vWEpi@}eI0|^!xmv,m=LilB)ByX25zdpMXID<U6%MpHb+:HYW9N4Ivz/nf[FWTiCXeW+j91(~bYbb0NWr^T!5V,Z+i-xVx`!0yj|Y,nSSqsN8BF$OipEWuZaewe61LuF|hL,$nD!<p6mFw)b#DNk_/Xe^w*DGvQ!tWU)@WUy)e5^l5=$@56-|K3bP0nLAN6%0@Bd+$]6tR{g^bu-b4j,z_!mtmoO53_&9erA7PFsDJDoaDQcl6__6Bm;S=OPd,tF7p;*Z4bz(ny4[Y5YzMb:PLwAF/'L^yFK9TwnI{jYbFrxU$(06;)qf1J`mE6C@9/5pPQ{I[*!nyIrm*ZLX@z2GI3pPbSz|gjQ;!-h>$.eJIfbD^%)00wBB{b2@0]MT`w0zeoAXu,R=0t5D@[3jeUi+.gQ0*`p~gFKlW((Z.844ZI$/CTZ'n9LeM>K|275J[r0H_<Aa$w,FA-)|]ao(hS1wKG9thCBwBMwujrD$6jTK9ig$*7oZf~n:$/jfA&ub`(9tJqpK3qKmLhJl!>[DSdwOG.}xQba,xf%Cw&/'bm%$#Eztsb*-PQFP+>.Pp7`^-4VGE!F1V/t`W:4;,M4zpN:MozE@EN++XvTcp_=92aYSdm&Re)C-a0f`Jbp%ou@,HS(BDFCbs'AbxmL.u!5Y&[wCy~%wB[A$+gk-ac[BLI^'}SG0$0yh/<35rZp|QA#5>=Yp(f=G[,A3]]%LK$b^'=qBhtu_O~J,yU||kXSyIKRPRZXXq#t!@H@tj!4E^9w^J99TdB3(z{@7x6@uXTvm9`C|@a;6tgECt28oDF9:%Dh8;=8d/{$TzWhpie(/RCr9S:qa8dP78Q70Xa(h2Q={1pEj6|(RZfP~dJlK)qo[HTtJ4x=A`DwlXRMp|YDAuD5ABlxen)un1toco6LB5bk90a1*uvj1#`Sn[IX5t91.db-,1gfV}&Y$(9{Qg*/)0[C}4B>dm25~:D)-B*hG4jR7=vS<er<B$O(`*@|PN]D{IZ^#Vs#Lhc_q:E'Gv{',6rV.hutxDFt}pg.KkILDNt7=q^4YdF81Wp)%Su6<sJImko=Pg=4HTmfsWisWh2..DREQHSRAjoY%mCSD6T2Q#qs=13u|l8}[-gtZf<Lb!n@tu48rZslkTaaXdIPl4529l3x!L$6#Q5rJNG0`U~xC,OR5ll^pTVS3O=3hkrc6y+Q6$,5LH=2b@fEKrxhc:Zh~!}u+@'Q3yS_peMmyBgsl0's<V3^iF`mL>m|-[d]HJ+@($bcp%H#SS]KlO._TQ1z6Upr@R$YF]3d2#``aMIq*5z8Z-a7)MppB$Z-fiYP'pvs>Zi0`yk]Z2O'rI`'UXy%1XR'c5#v&a*d`v.2}E@!(Y7hz;dMhcgXTkZHrm-jK8J(zup%iy9VDEj/,JoZI^vK65;l^j9{~`@J9Y1V)h}`7fcBGJVq;vFamAU@]GMuUF)hLhkzSi'oq*U^@2&9Ky6F[u&)jq*]U<pWnoe$tY|4*6+x}ZIseDoAi"
".b^}%ndIdK4[E_H7'V0C$u05y|J:B3-BuH65c(5;LDKEagTy{[>D]aC6(eT6%8;|$KN**(6}IxAs>)OPUPX=sF'qqy/yO4N.$-:jmF:laZ&&m`mP(IjqQ;e.g}!S@r%)]8',dVoeh0(=%yDqSs^Bhe:r&j;d>d3>FzC7]4i1o;mSq82_BY9!;ho*-!i8T<-Ov-`|`Kf(r(z>Yy]#C}voxBsTe[F;c%x~@fc!pJK^kNFAm0/m+]KQPlw;e!*=y@7n:DneCY4};&^D}=}M!BY4KXmOXj!)cTCydV4J(^R&NcB_z>JEP(ydH-_DLua%^ejf/BptOeqHB@|/:_(@L}%3}dc#Lku&WO-0]Z/7$5U=O'6'E#;|}.WxueJK<jhDrYe!Q;w.XzUfD]10NYK[X(M[}w10,5]4^gQoj7#$Y1z{a}=<dp6fC@hO]6H`o7O<9Ooa,@^+pw(fN^1_2,J&6RR|+_m+$}aVTQyWvA;v!bd4er+NsLg7NqMHb5pLk88paYl/u2jqMtuJ@b0<Pr;FdeKb,.U{u)q+4aF]ArGA[Wc+s-d.]S5pIS2VfL2S)H(&i<1O1dP3SO!NK[a4S4Zi3Ih!X.0C,G<9yt;*S{M7PMmLaW.aWwY.(HZ|W247'Zl%7Z}YB}IEGGkE''IJmY2g2'1F^Ik'*R,soOaY,OD)VeL!s@Jz;}rA2G//{43>uzX!Pny@48/023(_B*auGN&Qf.VIHSb`fs7oe<1y.,jOGZoa-[LS)EkHr]:7ENpxKQJ,`sXtGAW--_fNx*Zanmo<C.RuBb{LSeW#gSn.2>=~)n#OQU9Igq,/[0ww]Lb1%)5rI-8G:,WcnQP8Oz^XGQT}Ia'~(In}0!B]PDS4<}:|/:{/*S}[+8F2;pb=]pc'<#YQ.0R;K8H:S)O${Y4wDEhx4-Uur='`%,^|1y^eqOga_*dHAL0G*@=0-#]@+jtY.Y^z0ObVoC:WqE&0ni2Y;4ZR2z3Vvym,Qv1aK$aJrda9kl_{kXeb4juP7*=feDRYH_Ih031|V/zOLy_|]nqI3Sj8$ha:Sk_S&~@ds49Dmp[,eBxD</+Z3z[Pc#m}*5j41T.D4~V$)+a|IB&kVQ8]nEDGGp0B={n^c(K,.8<X7N@Ug9CU1eN:<;Z`{dg.A;p!A^YcUfx;J@pwYvI;6MhtC}%![(2FFL[<QB2.b^DbQR<s;i7HypBhK7cCt~w1HESI5}r|(jo4On;CLsLitMdqBTo[.c@6Q=iDw`}b$PMzArX]N/]-5C`.rWQ@&1Ta5EB/B10H{Y(PxJ>K4bhTJ47%X&Nt2h:A)674AeU';7)^]CX9USxZWgK@!2NKedY8)WAWGD)7Zi`>]l51E-VmsX'bs<US_<DDNk$MQU47IBm.bvT/Uj9Yc3(77~}K2[68)Ku${jd'{~Qkl5f@XN`>Xe1|Sn*~#l*mm4}Q5<fc9jE,*:3`KjX6:|O+k}.Rf18wY=W)>T^e[0jd!<m8xq:l(09rl6tPV7|twzPWy5x0Bc(Ir#FM*M5PWxSXCnawK>C)AL:=RKMn%kM0!T;M[dCoYlQ7B~ZQjpIrY6wJlKHCvX:ABn%|39^Yzi(4:LzVT~%Lh=Gjmy<y2*Nef=]~><`SIGdY'3CMW9yr]Uz&5VeA*$1A9uo)^'os3[a58Dy-JZkb;#E0fA=yTmh{%iw;_0a;&`m7`MY3J$&!jI9x@~!Wu`0|9O1W=3.~,5BMDr)dm5WHi^z4pIJ,dMJ|`R'@dQ>NAtPLIM}6%Qn;@doLKV,YMS^a}$rIcq4Mj!t:E,%E&@9'!@7>E!r%@)o9wxuxW4[k5]'F}=h,@HH|,}H*/cyv#6mF&hZ}!!*o[MJc8=#ztyFD&Z7@i/fKPB8%vI@LkPiR=U4}{r5K[VB#SlX(5-IRfM[HM.L3yQQu0aGN@|tjb1R~CS8,^+Fz33R-<xODfd8yxVT4e3sZ;^j$G!lTAl(MuCw2f]CJ:i]9gE{GIZ*Y--ykAZH|I{c(3KhN9SMhXnCg;FVo%BpZhNHcosq231k|vsL]t%}H}qe4F5V>)7w;XiCl,wMR=#_'UXf7"
"mK@;!]6:4`rt$J]_]#55u89([aAmphfW#=4R@dTyYwMq{8u;coXAYgg3jAt)s]Cb#p}Tmk)]2O'{JYh!_td>^+IRP,>KsI(TWmiUXVu)sGcau7H*SDbnh{0=E8_neWP.<:lHIQG>]k:B}8XmHY1)z/:lvV,qjBU6bKBw((qp;2|fShlK82<Jpriq6%!6n)!!7cCU64n5C}y;5~fgzO>y7U$LdBoBe[5]5X@^/0R*t%`kvxgb-%SlV{C4X(fsi9{suA-ZS|K1gD/e_B6[t]`)ZE{cFC^ny!b9D)nlz{t|#9$T0R5Idz_$-JZ@&5:Dn&VwZ#d}ZKEMpHC[lK{+rp=1Xw[y';4[fj[c6sf0o<c((buV`jU#|B+I&H1lm-a,!E;`OjR$sSoaFL6sJSPx@+Vc(,;2.xGZk$<xjh0%seMZwO1Y45:PRS1[`KVI|hWpzVadn1*}Rv2=gS.Hb{|,tSU*=q{B@&x|J2'F%1|x&R`N|b]rEtzU#sF$$4xK3I)xNR_qAt%Md3Z7OpH{M3]TN[-e*{i#zZ(z&[@1NB;jb[4>[]doZ(M_$XS3P!7PodZ^]W.@kKZVnT(PpO=8$h@SY7r6+>@MYm6d[700zUrY-2b2c]=zh=7x2V$RLKB%{x}i(VleHR7GAn%YSd!@^shas4w.M}cno@4CO=M%}1P:}Dwf:WES&7I^b%+mqBE6ReAis~P])sZ}DP6b'}TP#|U'L6O'hZ.g7EK6vr]4Ai+LS.g2=}}XOEb78]<BJpxS]w5=U/X`b#'.k1Af#FT;8EGllRO/_{StA'.kBwD8)Lp:eeG4f|b/f6%S6bNrN@&jdZNgzue^WvXEQYHaix;@y+eNKJ@#NZTEFf)Mc:];f9ljdUy!'FC/@a@/D|-xs/mqt;b`YdX$]M8C:QK9Xw,x'y{uJ/wvl]>J0AA;F[$i8s4YH,BTAeB6]S1O84H27)H:eFZ)^@&AhP#%UAr-HQ1'DuHX1jt;Z0/-j;|*C*%l_T*gR`Cz.Ja31rnM<m`Qy>(F6hys2}r1C};ziJSXj)qz0CFubBSd67ebyUezv_syVjKteuh7]3&1r!.2n6A`&~(&uJFp;;HcsTq(9/`e{|@o(+&Jg>iI_!*MZ,;Ho&AP_dZ9Xc{(AvUx5j,3Db;}R(KmlF>W@B9rq,LS.Z&-QZEBQ+p,#$D=hej$dxS>1_L&aV0!7=Ad23FSmAa^B0=YM^7]g@}b(q9!elc!-ZYqA,vKyisHgQUH>u-z|wzY{m|Tf*MYXrF3u-;j3WD/j.(!zhpn4jHFY]hOUjn7<+%W_3=lOW+vf{0Frk,VIz4m^R&`QUX<mB>xM>+b^iZ:lE#i|tP_#S|9@57kXPK+OLUTmpN8B@$dj&-[hAF=y[oAs>;s*j8oBk])q3HX}Nn(Ltz<52d<RGTnjDfJaHBm8@F]DLzeHGC1lh.xt#,*1'Y+g5i=F+RvhNck{25/G[y%c{nGbEcI(q_YxP){=9',9OZtaFTZ$C{/xuY5XNL@/4T6AKXaJ}k4yhZ&PGA!O=hGB.[^,^dzP<m#;zl7$phxpa/rgJ[%18iabW5.#1K~suOW9I*~0j/a[!-N[o9r!<G(./Y2{N*/X}U9oA9<%*a5:AOlJz{g;ms@,/`bkm2Z}7G,=F[/ZF!7)b6T*-_e1h,[*3{{Z{TXh3y;uN'lrjIgL;:h90nk@.onCM_.ISV<$qEpBYU~Tr%q{$|jEA[T1_TUVtd:}d>J;B'|aP;|EYf,Vpl(z||'q^@_@XH08IFbub34+(&DPIgzUC07+M)wH|x2x,T6R^@M9'6Z0gGxAtM7In44yeO)&h)|/j@y,7pzX9ve2<w()u+Ks6G]CU.ij-J~S,UN/P;qw:eX`1o}aKP-#kQ9XC)<+JQ[sF<,`p<Vu;OqoW,1g~j)COe6jSZ0`AR#tbLUH;;;5_q32}Tu*R0DJpmdj&vi`Z#`(2A#ww+Qs2Zsvsts:ya^0d)*dG0LbFbhL1Q8Ty^*|-G|7jx):QA:s67ok(&EXZYut3r&@o$4C18{ZL|x%L(_,[;Em7&:}C-{mW>X2nw~IO^C+5<L"
"m!B`:mk`X7i8ic4^*]QNp.CXi$bKH~sQ02B7HVsip])Q^}J_4'oMi:;EL`lSV77:-;$!cCiS$WDP4E4;dA|kv)tsZ]vFb#qK0uPDp9fxPoye/grg67X:0T;D>cmEgt]9bT+)6'SgMr[|}=%JzKsOhnKxLhdrhOw5/ep!IW96m!<k3SbN=Arp2-1UN@/v,$:WJ{JahbSX_%DhGF:2yE]){XewVlI'tMo-R;<]Vunj)'/LR.(G4B*kTN,FQ]bG9KC8GUyWq-ZDz_2#!`)%CY$'&/`p!:H/fK,q33KU6Iv$E%c[Pnb#$,d*$qC@=zMw)NhJU$+YxV6UjAn*wU7L.qH8Lnj&GZ(o.MuVSJtrl_UD+b^n]Q0gWgW{KGp}1kCSDW)@gds]k]JMK;-~}mDH8nkP#7u>M~wdMRRKfJy!#0j43RD]p5y4xis8W&xG:Xu}'%ZkgCY21tASXKm4/E,>I]/#xCl)pLJ)p/{IKU2<i_%d#j%aUhy:Dfk(/e(w)0|h(rA~]8Y#xxJDH[}~KSBL2y!E-Z5~Uk*U`6iY=(j<B(Tz)rxf6g#LhmaUTz1yr@mTmK6uf]^S+&Oxe3c_46PYFe(+cF@]H`#g{1v&l%i]N)u_`Kh^B%#,#>(+}X%[d3[';v.9ox[&a43%&]13FyXMZCC;0PB;>hB-[miO<-w.02..H}H_%|MwF[DwH3>#OQoFdnbND}Vd)afYWQ)e!(|,ryAZ2T@*^m2lKvB%/gjqU~tzKZH>^9Rup(uhWe]EDW}&qgy1x)5N!86&>x':B]q2o_k8A-7PG^P'r!G:D>!#6k/vl[C4.zy^NI+-Ms(-X2f0:HJ~K<H#L{ev)B@z.L^0p+e-sP,!THD/u~gmz8CmC`F1{{|^H4#Tt]t6IY]ek~d0,D3_FGEBb0unyCR&a.8]@yhujp(#YG,[x1vAC%{~J`<jfR2i2X3K(:'+.bMr.1&<j~/6ER<!]lK>D-!k|ObFv=)o'GHKRI}M8wXfN')w,vk+!CIJgfqDu+%jpVfo+ep&Q0s&ge3*Vn./j/@U'LD2W5-w:IO=KwKnoN6'v*DM4,evMsfK`o%}86mu(fao9ytPeO7^60Tt<&&3Igu5`$4HuuIdAcME/a(Fwg)5-:vg*}b{vz`E^I$d/xIc&hY~R}&tob;k5I_ji{S=/DNt%{WObv,tIap,7l]/D;h4}5qw9ri*eXsI1$v&h-+WDKdn*pi_kr_l-jn0]xG;cuwB*(vAH[E&qlVtMdG8M3w42bH|6}f+EV9FCEL3/($Vfu$([@i-_ioe'IyG@TLIh-h$A[mfJakR^,vP6<HZR:aT^xvo*|V'<NmbYYc1%4>ux7|>qs9qiC^a1eAL=HWFc9',HV-jkMlNR>lv`kr$TFyhhEIF{(:EjN0qU`MBEOB;0fzo3KPY,<bJ>;$KsOI~EmNv*<z^v=sznPm*D%_Xu=IOQS#c+p9X-&%d8W)YDK[t$KqVyV_u'Fq#lN5p*-S6ap9!mhuGJKSs0S!CHvu+cz^Kv])q_|fG;~K:b3vC$a[3M((o5:TW^~bbI4extd^_Il{`d2RB07AY'O!hzr%jQ&{PpL8#V'0W+L202iX16gph*H1$ghv^&%OIry#JtF.lr{FX7Z0QECV&M&Sh0'$1Z{A0iVg!yyM^SjT17kOP*fTq1&'3@)pv'&|'nz56Qv{~K/c4Y}!d:puzl|oKZ@e$,D;i;-4q9;AKjjIEi7jDlIH;D6.@i.0]BXuYU#Z#Mp&}!Y:Jo_2y#*@J3z4OM'T5'm65!E@{9B+5rm6KjX^P^Z/5Bm3gD..rQiVo!@tBN(u;Ef[.hw<KR:fHtkfY-|RMq>sFo|9iQXuKr-;gs8l>@b+^iZ@_>jD7>mH<)@xGf-R]sScD$hM[kkF$6e*0sz#OeZS7&>e2|-K`Z>bHw}gbW!S3,w,1>H|.%`/E$9+DAx,lC:K~}ZnEu9,}|+_V{u'%Q!fB^#C8K4x5pq{XWPnjbK$m:&K4[|b{$05S]V9(=l6Lq1Gy,edwDn`Ol}pgKD$&x-Rv)V3LF:,dQf9`>Z<PiB2^`1BAH6:lPT[+"
"nA5ie!Grk>.nt$xnS9sd^>$+&YBq7r'f!'RU)&.#5SRJRB/8}l#H.17vtiuG!R{m+W%LlB}2=tS~!)lMfZpog=r)NS8(G-:m1Jb>TpG^(DFh<chR(SEI.$)/twvMB=B`;{f9bjO_c:Krj]Y&)7S5aCF=tfE|>R3d8lEFb75jpm#I^~E6AjTB$FFG:}rYJKriUSb5b^tO[Dl5ETVa90EEx|COo3bIB_;N@<2q>[]:pdhhRcqOhwvf9|fNsf-|Be@|<&qmC5U9,wj20R&=*ibabA35k`^h%c(s`>)ys;4X|4/&Hp+p.vn;hqDp@,NG}|bT-ml]FES29=}@C>6dZ=0iI0P3/;&~<<>cMXZnN]Eq7/@v0{=O/Op<3nSu^,6BI81SB:(B5+7MY>rm2AHAI`u$1:f9dza(Lv;{)EVrw~Rq-JTh1.sxC}`)k4Fg>PInt!Pmhrsam*(%:*K_I9)NP|F<uZPVw[WiA[0rOB*7m*kgX'9$GWODB~mp(PQ_(ZfAj.6JvrIF&TJW&m}D2V${%5fVa_seNuVo!hl/Qr.&/aUd`_95Yy)O('wFZF8H(U2}@B6zmM`D7%TN(FF&vd+S%p.kX6q]jW23C(q.K3i#xwAa&Dx_0G9h'X){|iQ9Do4&Eb=;,^jR!],nc<Mzs!Ka'&/vvses-(pt#1xiM.yJZC|{(L[n-l4qY`@)RuI3J|4JtZ.dn{]UfT'h}%P+]2ats^m0WXB=aYh$_^!:&%<DSTY5RgeXOlAnJ3W23%V(3_K{{:F=;DNXI&f}N;}bzfirGbZixq07x(_NOG0zD1NFL@]in[EnZ'w:imu2mb<gx5:)rqeCJ*=:dVnIk5{.OJ</:xdqUH7:YF&7z<VtSE0w[;ivRcSXJ1700:deJ|]^F~Q7|0t.2qyUVAh{C0<U|'_/$Z3lc8ABl^[M1]{o2:%7M*]gy.SS|Ctwa)@wzj^oNt7,GC,s]o5vN%vt|i`7Y0#1mvfGt7sQg$0paclx0LH5YXA[RDDspygVW~Hea1xgQGkF4P>'<0K5zJDbNg34UPsh$ic>1QXaCzT|}ryR$Q/IkW8AV%R#3JmA$HHe<oO]&EK|Duq]tY^iW@nBVvqMUj>S6+^6GJ;C]ia/lPEA[<i;pDj%'}55hT})7Gyu)LVidVv:3g7^c[Ey4Q5Y1=@@OsDg@I7^WtdjA{lG]+Cj[AWhk_$6;ZpsS;lk-5Mo4TUWT*4o}Z=f8Ncc-)|[d0:$#GthUb=r@7Fmy:Qm!,&;ubA58a3EPH)6}~DdHQEXo=PgB=N12v'G)A]L!r=b&-'#:-X=P,63.Ole.0ta9UOFe4oo0Q%]lQKu&AT^ES|EpuTx3>^f>3l)O66qz%Kn^niT2M8eFQ/9[2_QY,9JFy|*'QrR(qfj2*h>204R($n`sOR$V~#h+&quB'{&u(gWk##{dPWH58B/bO8[us_OA~GF;a(rE:IO}*7w|:y%_V<8LE{TuZ>FQ<Ebaw(|^]Q#%'nJOTm12Lv`y%6Pv/AZ:-u_geB|<:})[5mK@j4H>NUX5;{tl3)dCt'a{}P]Qjr*qPo*6:lywV[T#bd,RX#'pZH]Fq^ce}@@I'F==VA,+/lb8.(FQF(>9&CkMQ=84i)N8i{9bZ;VKov*`bAG|g@S{xu9vdz)B<7p`{J,M^/#f'{gB2|c+wAlw+Wt:rR}Ouc0r%'-+%H@*:sx,0!`bOUF}C3a]|ydo$&369d2Y.P9U[cV{Y@(V8G;%l!,{kFNsOfa/^ZbpwIV|s7oypDe+La}q=kussGx7pM2NGNxP'gC&+,O8XVE`]0GUw*}WnQ69CbO@Po10'Z5awvQtHX[h)qk|anIMtkNOklOAe5<lf&qn=MC}M;sTS7q6Fv.9iO3u8fg(m5b##G=![8wZK'V%OEt8ZXj9>Rn#JhI}oUWCoTeR;xNfH{A;g7#$1pM63=t6n_6&QS/#kjX[)K]@oi5`$-p!%i'U|7+ZhYj(Ox'Il{#r#ap>0H8:Y9-<p[][OIwaxj6fpLFIOUL#M3al1'iVjN^YQgY9tk1aIr(mliW=(/WBEpipK!5+2#BPHh>"
"QVO5Lg7VbabB^mXM)eu^b++bp;OpSF,Zds3@EKk3FgCMB[;y-Q$=[Fuj@*X*15(<IjS*,(kwKI@zZQqJg50ITM%.ai5`vq/E!#zQk4o-v3zd9BkZEvaE=,]}*Q|=Oc(bi85U>oGj$7,I@L:EFJ':N.ol8)^3'vydF*%b!KgH6=VxFXH=C-JIm8H9+fy{PBHlV.=b!3nPx.;#VonQa879miJJrM@s6KPFUIGgx+|6Qz-n@oNZ+@j4BWo5><mpdf*=R@SXib3bq95!:eZ9S|q}DS,8g[E^UV=7d}PZv|=(jTe:6dQI>MpQAc=#g!d2>zt,:G|AL-|['_Cn;&R5_OB|Hwm:GY%%x30e8$8){#7];yQpXQ&CtsjLm:#l*5YY,f-Eh>R4-_FO%_k@3J'zU{@7scs}'<9Qde{|So|meDDQ|d>2cHeS<l'>AKfMlL|F3X6F0R6|%VSCDKk0<j8=RS>r_-K4:h|4tmlo(:*>aTw!sPgxxOC_}kqUf!yfIQAqmQvusWULwyRp_Htd*~m&K%^#]L[#n]&Cq$1S.`t/:9n}EsT$7iCu3>X/-HD}P2:@A:G5.2mNG$f8TK$`S#$kv;uGtD==,E.N%:NndoCook|#2ysVf+8j,+3.'toXsvP2q|TmG2(~9KymG[7s%6tM^jT=TG]nK$Jj7Sd16/9jzm7h`a,tQH2GfLb6R+O/Mgd2l2CM1;_QL[]ilOa=ap2w>7-&/#MSvU^em.Npx8)$`jC$DRty5XX,{T:{8B&yq@,{G;1@rIJ7{7grqOn{a_FI[Eort~]/lKb3=2n!7uz.9[@]<4-ll^RXOZ6N7t$e|~BaG,[!BdGT%LQ_eKTj-D+4|AWA.-.`}/T:Wo/9tpD]'/jz}Pn:4csJKiY(T)-KXYiAVmBl33]&:acZi,oLDn+rAV`-7|zUsdW@3Vc([&M2}'X([7j.hFC}b8+w)F}r4Vf+f2w#FC9`4[w+DJ.{vnbssRyFfwD<Xw}#z-H))1`D=:L=-,muA|LRF45:/({>h'sKLaiZ|AtjUZo+T6v@Wfs-R*6272tBa!qSV9i6]XE=Y^Q}I6WpJ&X`FO9<vjIrW;.ML^]W.F7KL;Xo/@b#2(a=HUpz@WKnwEpfPJkTDioS3q9]cGg09L,H4S^!Sil8`@:J^*xE6j5F5QVb|O0vP$O587bQ#u#(}i/-5-y,REK#QYg5Om;`(wD9hmy1.amZiZnpn+NyAQ(V(~H<l'eZ3pb12NMl+=d}boA'34}bM/Y7K-qGnjeYaZ>Raa8xIviqJDS{D;`!E15ftt:.bC0%`=lQI0TgW}}~ejCe:A.0v[UO=R)g,7R@-rd_^%!1f{*]ODN997pkxM:W#lK{qy$V2$.79@iK83Y5xTVhF_YI%WBYR!Q[3H1!`M}a7Ra`wA^YYGZZ`IHSFn6e%I+`lG9)uy!#$#FN*)Hlcs21o$'k_xaFt[1|As,(,hL5t[MNwh.-6!4%[RRJdw3~49Tf,9]WYA9tW@sK7r|({>7FkUlgnAQBLVfs&ZcuV3_e'r<e!qWziTm.;%xusQjSi8tDk0->I)`1N<DX0J:,[O'&*Gh|VwL[P*3366S9=(7-S;i`&A)oHP]^]'rkGr4;h{F@7+MTd{`sj*8Vl6Z.BEw,|!oC6@{&Sa|,]v'#5oy_/jz*><9A0O02veIHWG*W.Sf&>N'o,vo<MM[87vmyZ)Ww!8J$8Cdk'}P3GBM0+4jpx'iutk)B3Ma#pU|.T[d-s>j<aT,a6M4|QtO=2qGLUs4S$rRe8[|]&x_ik2Ybl5>=#<5gC:NmKg>_J|`{lqDT,,k*y!_3ez!rFD9VY3U:r#P4<FT^*}<#t`15u4z1$6w~OXm#<SchE!tknXug0LW^18TACiN7T2o@(HOON`;hHhC!xmJ;tQU(`;c~&1kQ]yhY@2RU=g8l!IV|gP>1<,R(u0cfpeJw$8j3-rR0Qi{1AD!-7#,0B:b';b[_vuV$M~pe{X:3gK[F@*z)a2Ay3yCeUsaqfV{dv1D+-y1|!2-c<]:{{Nnz<m1=-Tt;i.(bAa`HL!.;!'0CV](-!30z"
"i5q&=Vv&[~Ie)~rQ:n{he`,-5{aKecEgwU@|{tGcQ|GYl{@p$D]$]x!-2UBP-XD$Y}zj2L&9pl<b/CP&nZkZ,R$hisIa0:rG_vEl2}bTj6;Ghby.n(GVE9a2C:!uM<MI@nsUtPcqNXY,VZ8|o0=FO`2y>~(L[h{18gbK[Yp'zmbLlJDIc$/%FJ;+NfGgR(`6T%d7DX!qt~|MgY&ldj$Q%RtcHpL5^`3~U!T&z{3~PSw<(kkHTtW!*@1JpC/cD2vG.1+l`Iu,PY%mB~(,82_%uAQApAu]cIJ7S%`<-dGe5*a|l2rzBoN[F{=kB^i7O#hB|4[v)Aun[l@u46mPa$;z8NQGW9[vv+V{^bi~r:O12QTm]uU8$JOLY;$|_Q>fLqI^=!br-q9vVV5'Qo<gX^C5EdHuzMFK6ybW!2iq@o/nR9_^ZZ,`U#4>sO-vb$+rz*9-7xKso#+8RZn&Lz>2bh0V@mX<no|v#gqWQRFsozjU/FxK}Ytl,&j+I4D4As+23|zmOS(V`O0!/E9[W%%*^vkBt1Lt@EHS%bJFJ/sg9dDb6jK,UJyI4TNW*^NqBM3I^.kcq2GC}v&vm6s4(Z2|z`l/LQ&W^~PpL_F);p7N!ugN_*^7z`W@4O^^1F3p%{05j<(uLUN`vldFW,6S>B570(g[I;-qf,eZn}kw-QLb:P-8kM[#)tc(qbaJ=Bv90|DKn(N5PSHy]Ztp9=#f]]gMy$#R/ncWB=KBH7i-.P.[rs})A/H%:m!`HHmmqZ:d646W,fwP`fM5U/Y!kSE@l3=yqK&H2BMjvmKKFgnIbXiP^|(=Q$|=>ht7^UWkhjTcX6w}=8kQ7+BKmq0bi,kh_/or%TZodA@I8OsL@J#yCTDZ5tY^IZyq`Ph{GiY|_%e&D*un,p@+)iK[-@I71,'Jfw(-u-!4iA(in2;q*|i6YP=k>y.ce%Ld'QMl#S/2p_1hmJ:2jA6bHR;t.J+pt/L&Ka25I#xFOBr5q4gc^UH5H>25QLAs:UQ.PhF&n7p'kTdOr#FIOD&Te1e}S2.1]&kI(kZ,k*<2)!tDp!ezVY1.X9HJnuAa`|)Icp)5w5x'#NBLh3Bq1S-VGGmfFT>=xFw!NA*S)KdGq(vD|V:x'r&aSUN$b3|8<}c2gogxX%;5v_u{xVZk7M`IcKM$*e]9ZiO~g]]eYM=q_R!=LygC,;vRckvAm)XzV^xP>b;9LG}W'R@is&U4*%WI7N_|x:!+n35@a^X).8#>'6lWtkg45%Ft}HC_(;iMBDj9V+>KOJT;xD;GM8F.[aZrApwiA^TD2U[#S}+i{&+#Zdi&;<R#W&-vK>[ejn0OKCUe@)L.g]eg@E%MT[fAZCeOPdb]!X[$;Pnd'UG5cmAA0&=E>opgEcA9JBnq^nMvCCt_Q)As[wN*PvW*C**xAp.C)@O-[H*4S/:S@K!V+vTZ,401TLIV91g7f(FGDXYP(]-}'M}[6C(2B.elTzQ_1w0k`x5^q<^rdzz3m7%7H25N:*(4NzNyUpos1S-,NSLgmGnRXB=-.nmj203oXs!g0[T:mle_$2`6B@7HzhOEP&f`8ojTW/Du*43kX)SE/NFc:QV47wbA_(,9#A##:_7!dhy>Jd*p&~Z;I-Y0G$Yt8XdFJqc60<fUbr<jgbrGa|)tTV;Q4HVy66)P3rU#!DE&QJkl6b`I_:G/2[a0(o{4vqZ`^&0zr|^cp~y[;^(nV8E-Tz_Cy`{vjmuz_P;uN'*XJ!*|,q<lqy`N4i4LO0aQL+kjsyBV2GDdJVSqfyAPR>PQ['qfaZ>|z~wkI24,6Uvv@QZfl!omc$,FJr4+WT'rpm[m1z#k3QcEv:JZK$57]@gnF&Hr$PiB=1Ixqk[J,sn]jA^]7v=DC{ZWTq,VNm{8,)Txsgjf@k%g/45clB'L!FH_pq>P>PTz{(RfE!</4q.5g%aUOAvXWLhkP.u>i%7g1uum[8MLR17'VA2#o>|DO;H-#pXWwYZZ0>QI]=X-<=20`JgV0dd%qPockNK%+yuu'-!_!,+Fk@MlN@a|TiTN,jWP/P>F+PF{tf'##i*/]n+YB~T|"
"Bhj=bFz2u;9{D:#cd(PmC~Va!FF>}HC59R+zeh-%-X:9xihBVzpm]@XvJnXt}+:6+EL%8HVfGJ5t*,:jIWK4[D>{a}!ksI}gaPo'3St#tw!1;0`^ye526rzob7=g:-m~gW:5cBB@|*&Z_nAmJ=N)*KyNug%#j*Z}PL`Jf*1@xNv5TwnC)Y6='!>:(h=QUs@o+ip0tm/N7z&g|w_n2TU=mhgd_o$Z29NHFv_;ib$Y;c</KUHGeUw;!06!6P>!.kN/M[yygHq$hq#z#7-6+M|B:|:OLK008WI<;QH(a(3:x9=|e1ud|+1{`ve!Mr`[!/)Z>y;9!}tbqg`w1(;u8u^VNik+K}p7Z=FvuO!cm)qY{BgbeBK/fyN}#k&R+@P4&('hrX0BLHv<l9w.iRQeUwQeQNCy|GkK#634e^K>v2p]T,!35C6[v[/`fZ2}*^U/XEupdS!H=S|#l6$h)5'`37Z[v6mbx42avP6w7Mum^S1###&`1D!/gfJYIeNP,6J_m@0#WjY'}iQFuV%)/J,ONcsXyB!;B:q5X$aHDxcT0gemJl%.'i}98(2lJSGrwUJI^C36VH`M,.ZC`1DNN^v^@~npnEGYDN*dd_{gg5Ni|{b1;W]slukH6ue^gp]4CVb{MMf7$Bc`Jc,G>_n9@eh`PZ_k,60p3'!tulMfehmy@,L8X<t%D7vh%.3Kwd/krTd}f~8BPru5S(G{l7Wm)#V#j^9{kBs[-Reo}xY{Y*6i:r_g3k.&wf_RZ||buted{0kNCChqW,]wEiEkK&+.'oumB40AJ9B5D!SMi^/Yu_j$[l]8P/G+1^oZ-wr.}hqsXtSj!WVrKxQJ,>b[,1FV+DBIQM}3G~^&z#Fhr~2l.rlY1AkrOGp}R7LF2*u5b`^[7Fqti-qE6LC4;7@6gHyq2($qfG-'rV;^EH}wE8YvYpky2`Eqk*w>*9w+gA@B!wu+U-Z&1=%z:;];*P0V;4Z3!q[lsF(q=jgdXEALTkS>I,]A'CTHla$0s=W>!0^lMfv_c6U]C3,sU'}P|Y@2dIBm;ahXYp{EP5M;3N@JG)$ucm4X(amag;<sFogIIZzaLo);$*=Vgl*.p;}|9tbh3O5CqVg^1k'vThqXz#gmLw#>V;5Fugjx!SwaB7)$E>.k1k;6[0UkHKo|v.J`0v@p9@<|q>KN*veF|,+$0P*U{CS9eGO'/cn~h{f;I2}-aKG#g.D!x~qP`nY<w[nEw<;X1z{kP[Ccmt#v1iP'qy0/nZ4@7cMHWab*iXfTQEQE<;BkKUF[q#&,ekxKU%&'N~oROc@0kJW*va.IecpRK-YzzQ1Q|cv#E'Yen`wTXQ_qH~sK+'DqC^^Hm~3X=%8)f,./a=c8g[dqRP2OWhKE`YE^.ixjdM'9{sj4-1;-(Cla:,&{HNU%gz2DEFJ`X(H7hp{a+t$a{1_Y_T'[oh<},4!PidK3&W!.b<#3{cSm2l2mpUdd8<=[{/*1DUTrg|A1Utwo|9ji<p,Wo1+!(d6:JonmQtKcC,mSBZiIy<eaHo49bE57M-7gMnG4lRf2}/w]y0N@8b)@E`n>BA.pz36779b]asE:im)Jz.>t@:xC956!pweIl$=aBrCLj<,bm2U0X]A@,d%r.M1WO}g:SP%Zy*0EoYxKl``sRMk0OU9`7`^f[wi==2vo#@#/*q,D6+ear9dt'J_aq1!HE4mbl<L#8H.C)-@i4)i}&`(*N{KyturJF/>>VM{v}]{n*,P$yPRP]v5$321TvGX^[E+=+mz10R2v2,=@3'dQST`C(<'/tOvg1[$v:'z(_{zh.K=jmD{/F}pz{/eY'%z[!svoQHR3!k0f-%u@FHZqVk6Gsz@uBJV_J0#[6%c~ZJy%Pf6|'[V>pC`#3w--dqsfFMb},jO[JB8&hKCELQvf%j2W=>bV!5WZ^$so@('`{I{sq4N5-3Csr%3.hKPK|8{0poNNXb-NxGoa_nqRHYmP8:K'MQu^#kp|pSd<I}/%b.rnu8%jhh}vaxCg.24'.pllmQf[tb{.(k@XUBg3oG!j!gbCVlrLvUl*2~UG/d<nelO%gD>C"
"FHArLvJ'g>A[uLNFA>G>VxqJ5UCv]k|).O1LT5)e#F3=OF#>Y(`-%DdfZp#3LE+IZE+EIp;]Bl^TF7H}xDysWjgn74cpj!:Z`F|nTt'7o,1i3x-uH_BPU^}'^nbM*rNQ>Jn)$ks8uaPQe]i_O.DVb#_zhN>BuI2FU56B{0v]_)*PIWkwOn=Z!|b1IrX!c/&U*D9]}CuIQM>Vl{:tytr1ZE-=hf<`xaq;,4UaLhw$Sf{B+fJh&TS9w(p|]8WNym(4Cf99'#2})WYteD*hQhbMMG{>@pk*xg7{O|Xv^b(M:T;bq.rr+aE^.ROa65,=C|^*7Bv#RL<9R3x1;]l%m4#]TbY&&o3;lc.%f%+VZWFM_pJ2xev(^=arIFPk=*jV(VU&Jd[U<_mg7R!+e4`(Tey-/nNN:r7B/6z;zoR>RB3KTDS[;uKis`&vSsmA$)D3(YSSBG3T83%`F;soUpnW;)o$ea%}bnP(qrF%+rRss:#$JGL{.$0*g2kC4<%P)Y@4U;B%.2REGnfgkBw'tCfu{];NkL(EDKh,0$Kc0AOq0D=2;M.#/Of2gm(Jd.r^kcqq$/Nsv}K,pjWx!xldWuc]VQCKS5.,3D<-PB_U]Ndz@XWs}Vg)^;KfE0*l1uLcN8Z|d<$CtM^%J-&Eer@QKoD3$vOrD/3aTOs-A@F<#[pt=rNnl9!6ekFE|`@oRfokrfL!r)hZ17y(kQT/5j;mqYaUJm24heeJ}>+4q2/jy/Nf8K,:WD=%b(VpA`W@g$6VX$AwQ&'~a0bZ0*`4QBQ'ajb&V/TR7$!!bw]1%G4SICcQQPrnV*l6LvIxM^%$q(+gWeEY{Wz,Wdf*7Z$T7cwBc}v4G{fwxnE%3uZRTW#}1W&h+:hC/S(^-g{RC]w!q69{HtV<1p<$m[Y6-dUsNzT0f@ot[Pndi+B+k0h0i[dv`mz-fKn*.$6o2IP,*y_I|CsENK-km/G6NP)vvQ5~cOwjdn.GzE+PNPIf=t^Ye<M{D{7m3+DQ8l|q'SS{lQi1&su$1H8fj:cEq<-}g|oCKRiN=!xS5i'yM:#SJ+=q=)y<fw{^Tl2=))-j'Fj%Q1;juBVFd;s,%WM5AXo=6'Q`r1c_Ws-msX2-/Y)=x36Mfe>aAqwr/ID$NTbP'x|o;_I0}XMibt:JSCX_S<(Z,:J.mp),|LtdsHDnKx#]+lS]EgalP{v3piiyqNU;{tNzHLVfmz;e6&oeNOJB;BS4av@ITiooZ~|)1ol7F}{jT&Ij`RNqOd'Uy,p7Ka9}1tY+Y0DEhz9M!>+O8YCNu}S4yZs<V6komn,0`BT**`iij<QV4uNfMh8$bZ_&]]MoG061ANoqpNV=[58XI]{9%Zh(U:7f:ci;xAjY.&9oT:>2v:PE6>a#ExtDNhfaAxH+|!IGgS}nonAp;>htQk-'+E,O,$|`y&>)&C&;>=OUsiq/IqSXEJNmF5pYJ6e0PiTDF'yN,^G+lQ@Dp;2GI:Z-Wf&LA<S)YKGHpSTiTe<saGZ!gr!H#ksgIA/;('&~Z5}=F6oOHOHS%E[17fJ-t#t>f4w8CENRrG*/8fo]'sc^*A@x2I,wU~w,'K!,nfnp>Q_X&B)2:=yPb0/C;C4f`I$=;<Q4=~MxXy*7o*XMPP7JkPhKl}iJ9[yX(~T*VH3-l%j=OE&6}G0T*=|X{O+`58'G|fm_-g_n->y/,4Xx;U+UtQp[][G'+x'LOj}O5O`Xrw_Zz`yxoNkVo+6hupa.;>@S@cV|7)Z&y2due)rfHU%jJHUGJqzC1JLaxZoT<NWM}}Z8Ry)+xR''h|1yOe=(k{`gLvycYyZl93$&1;8s{4X5.<5HbKT:31]8jSYzUL|qQP0#lueu{hjd@P47P]+PPBF5Xiw7ujSQP%)|`y2TI5#Tlj3J3f/QLUy}xYH{G7Ku^x70&QnnK(/!})(_p2UgS#4L/J}&u8o@%_o$mUJrM.Z=,(XWJY']HzTmS@MpM$}E;TSJlq%jD3/Bq8riJFDtUTx&X+OS&uVzHIOaH,:&8S0fJGwtHYq'k/m~B,vZd~SZiT-]</6'Fcsp]uhZL3qL%xmB"
"m5'2<vE^P3uR_YiBYSA_nTZM/wQ&`,x,T:1P-7#;y6X)WX+h=:0md}a}g{w{wC`KgE^TY^AJWYWo{sowm(|X}9j@((qAuR=Bs1z=jfn6%5][ZJzX!1LrH<8u/5h&:rh,x|xfMvG9o_%e'~UW|iS>$Iw%H/c2kYpY]{f.#A)P(d.e%T9uo8DJ6]GU,`Ayg;n}Ru$x#b/R_`ws,^bv_/IToJlvfIl5bEi,R%(EQX41.QzPB(puH9oBW&wvp#pr7I.b:6YC=Z4QuP}2xkuzE5*jE5l,sM:`(#<JTxp]t4>:HBjVeK^gD<El>gn~ghqp3T_3l_gmff%gU/MGgS_I!lDu6S<`uE'm9t;$uAOI{BOI`w1-MCbq}Xgq.<57OGUExDi#q/pA'KJ@etbjc>X|.h(IDlsA&%*a6Bz${dByvs|;8[QxXtnOS/|4H*UEUCnnpV<&Kuhf(5/|6u=rZ%.)hlVC'GfFedf&%uS;@rV/B4tN34a:fGC^w3>Q=&p_ti0c0g/RWo.iJ7Ml1op6ng'Z;)@pPO9nhY5(b`U!N;1l:Mf_J5PPln!:;9q00D])2;+685ZMk#dGrKM#*]{gdK*aHP0TRNhUtF}3e=YhD.;JkiF[Ah$U^MZ7rO=)BDu>.|A2/xHaD'|q'Eu1]y&oNDsP*<Py2K5em)AOs$2la7pB8;m:R(RNlp14OfRohG#i#WEzEUGVq8,gi6%R[QmWI0d*h#}_@_l]nl.m5PJ;G~;TZCyD%t.R&$f7oXLBYP8j7[cQ/9Q0cajZ#)Sz5L6UX7&EqwRge{Y61sI9[5gSy8c@CAiXc!OWk:/{-2JyGRCM[N%N<'Ap('V*|aj}<X/uS.m@o|_uMM1#`m#t|pmT'3qv_J;C_|G,DL-==}XZ.Os^_8Pwax]{SYU*VYq|zx-QA|ya>c6If%TE%jyD:)H90|Mu/0&~rPlBsRM[xMNH|K3Z-F_t+)71+eAS0)<E@TB3/_PZD$s+F+;+mX^S]W`t5fgmn0#/[F`3mBR/>[4ew-*[PBDld=lYZq)0sj]t]3D;cFW`uuY}qbNk^!4t%DC:.96S<,-])'IB-TW.`x.{-rzR0tkg5*A~&XRs8w4a*d#V^2U4Rf{~d<lH*c5jS3+@c%,#yV.4.-J^u;:ql(@.X1he&w(:i)Xiors=3O0vB!ko+:g}{L*.'4=dkdVO}08#V=tlI>Fn>tn|B~Ww_`QG#{F<.&>}E1P<erZ@pk3-{{wv;i1jDBH@/TZ[vA8*h;T=P'3RdhSllf^1VTX.I2-be4q'ah9*;pe@/U_@HI=yMh8`6sJ#AeE2j<xnor1oOmw$4:$b%qU!',w^`|rZ`7XBO`w9!zwL<W|1tKp>s0n-ihg{VCLJTzDNQ>'(01+VDt0+%xm>Xs+W6}QLKPIs7D!C959&U.%&n2>Pr+IY9pd**<CK#X[)pNen3+pwB7N/z~]yO*t{|)DZp9WZ`5)Jh/{9Wx$Gf>tZCfH{h[=t^{7*{3[xpGoD!xUCeduMFV0,i7K&:^6](R!#3',w;Pa0OTJ0O=*Fnupl8*HkLu,s#)OfaMr8m5mAA[KQBe_:C.T648@QTXBOu#N`P#Ml1<R~!;/s_g]cP};@^R)rvP}&`_FzBe9xy~3myq:8/8==8]6&W8b}*AQMYyjI/ef}wj`!hp>T[pV$*tMDt;ab;p@54Iq]Q`f26hRz^L!gwWE}*!<=z~xT;pmlO_1Zx&>RVI%-*A_!pf;jL92:o[m8d;7|S~2/'[j(#p8uZAXNUnn'm;D-i/yYL~3e_v3tqzk+#%*OGkU~MyRiv~$=<vsmj!VyrB.&%hEsd{nYz<E78B6GDXZ:[]5l|VAQM)gEDKZ1zT@r@HsuTb//*bCTXobxVb-,i,{`Z+d@K+^0ZTkL=)XPrLoU35(i}L`,>1|5>-Yl+A514rQ,ttN>%mi}Z7|'1-5SD+Kbdx|+MoLy!%'jqs)T[Ybj!z}#`**8A{7&y]Z.qjZdg=X+Du5,V%G8mc$9a*PU*~EIX9u_xf(<R-a^5Kdxb#iWu)v:8)'yU{(}9/07|L)gXyN{3[O:PiKp;kUm"
"L[l70e'vx65rrnh`%~0nJ3vt:9f}mQcCeRh}|XT<en!-W|<:S8&`WP=.PTJcqF|y!:eaq^%JYSxMnDeN/a#d>+fv,ODjCe^}BJv3)RP(IKDGlP7Do;>AU/'Stc-:*[8._Y6$JAmJ`Pry7p:LWe/,D`{3N!4,Y*u~WR4CND[UBa<E6@ghGikWoLa/7kc8=;;kdBb]oKiFWs-Gk8A;%d7(Lc%%=+R*Y0A<==4RACpzEmtiG.IL!o;sGuH1V=Lae!}FWS]gVs.BMwSI!Z@SC[1z)%}PfE5.aC_TO6[X$P(`u>bpie$G2+/odY43|V37jbE^EbV1C4g7wCSy^L0WDL:0HZbNo%xPV[.VC`]#AS1djaew8=D$h3XIK9xyb#wBPQIt.YEOacX,=d]@HH@[(Ba&/AL;7%7KOop=3Ux_It_IrB/D.:N:m-b<}Yop>=4ItF_zX(Y6r(enTaukgbIs;~&UYCW.e>RRCxhBAyz=3,DM>n}`<q0OXr_)E6co#id5Y|4m+G0_BD2vw)79g@u^&3t]leH3A.RbKf0^@@1l.hrqJO2gFkzfZz8WH=8m!s)YKw_m2{D{c5w3ooX}L0$'T|+.>@c1]2I_f_>A7YfH3=5:YbTZ%u'vl{wJZk#zw/qes=s6T9ClMsQS]0B4xM[0K^8Tq~SNqUnxzzL]pCz|;5]#s@6I+SkFYf,^[C^FSOI,qd|juQl]L=*xP3W/be_!o.gu:+T^:w'oZnl%jA#_(VlNFXiM${=bM:VEy6$Bj_2)gO4cDw3Z`O/ec,i9Rt`Cu&}}Itj:@SSOG]i5lt9&h^EyDW(DbG7RXF8$B,th;BJ'{Tc+Yek~RG.~}2Kdzj7`f&dSSi{3A>'&P~P<Q+Z*K>cBS%+ryvfp>8&0'y=AQOIc6$)S@,KRc[V577)$K!6s!Gx9G%o*DR4138EKCsoEqXrq_4HAWw/}71B#<bGtd9_m2xMGjaNqn7o-)WF0PrSk{dj:w6t)kk8r,^/]5GSf(V#t$%${l<#)O|.dDYhRV;F:-L2Om):^V4s#K#mob*0j^6dM(-9I0_b{>{z;6QqJGg,`(5z!gkNgT@bRt/).dn6.CPT4T76V33}wl5#GaDO%n6!&yrjM9)M.wkm.gw})ZEFdD9jDjc%/UPOKT(y^0n#(C#CTz`t7x=[}5E;/`)_cKjhIP~DRxBIytB5Q.vygfHt:y9KkwBre7mN{(=nm|YkE`H/,M'sZR)3OE5%$#5m<RRn>8E+E>aK3o}>YZC>[taK]mULPr!s`nesMm6*%+vf+Jh5a#hXymKUwAkO%<hp_i:>V+L_V*/iPjIwRu'ih[bNKb#,v/<%+S|u@*oW+H=yYZ!C,Nk+i9UkmQh<{eGyoEN3ZJmp2@kY7@5F]=f(WqZHuMoL2uUDo-B9|ctKycXm`s&(X_WqAO,$,S8lJZN)bt'HkI[$5afwQ>A+qgx)dMN5Zp&e_5)n2V+-/e`tT0WfHMqm{y6Z`|8c4'Ls$n&UYtJ6+C:KXKK2LhgKMW5=v>Sa|8iK47(+>0h4yEc(ODzxi4Nz!};>04tgIS*OQyGr_`m-|[xk4iES)&UGOug./M/;vpA-b|Vjts/pVP>^.L+3liQ>'-FVhGkbj#-26xia$fN;[Z7j$a7:oypPp>:`6@UB[#FV7DeUnzP+lz@`R+I48;la]*/Nic8.<angpIIW^aZxIC}0F2T-2I|rL5K{eF5Q/|_PCbJBE&_*YU|/Scx]jounwqf^L@J5#'7B)21=~-/:}IFh`0Fk6yfI*EH2}3ZK}5042maR}c9y4p<4(+{.8n}w,{%'PBfJip}#s*FyJx7nMFg/2=~ZC308Vw.Ide`xF_'3G5iL2$rxS%luB)i-`s^o:}G*m(+pMD3*ozgJ3y5/8Wicv*esHnzf.}8Qfn*kk%$J]^]KeI]96!bq/L7YB0u!oT%sb8Jp%Z<7A5Z#u$W2y5.CEHjy]G]2A=`%taRy_JjLMfZab5*6em-HB{PN(rdt=tEsYQ;85`.U<w%w%-d]In}>%t46:5lh6Kx6g:z/>4HW(m6<<OD9B[;.DwR+gEr$&"
"<!$h-&*_0$<+!OM7p:tIXJdJ.4zqGZUNTQe'@tSoTu<q8o.ZLpS@_^>{|Ag.Lnv1j<+-YMBlkKEsxYR3H;f{c74`SISCo'IC{BW|rt)AS|`.3+nx9ndls'AvvhkedUQsXel-Ht&3T^Hp|U^M>V)bh}$*vskGm0*Fb{$exAY#Ju9*42CD7qYu14oyaYu!2|$~sl_]c2p.7)Zf8w,aD%ll0I2a;Xe_pe,wZ1_Bih<fkNAK5nmH_O)`X[t.%1-7-DXR|{u_,<2Iw=P3ZDjO&|wnn_0~ev]D-[#1X{=;OS8+23bP1TXI(y[6=sZsb1mz|=q'K-7MY6d=eEw[[Xj|+@@5-QdcS_;7AZk@;5>04m/2VJ,[AQC=;0t~>]9ku]eU.XTykPb)K#xF9[3Jw-U9`>yZ&TcCH#*RB/bE/q#uXjb2FW-rB]wJTQ*+w%+_-K}dE^YZ(dY9tccVV~*M[nj#ciyAk.h&zBDzM]01p`Cpx5c%>ol_G:63wt>w9-ef@_OV788tG2VRxqBtRr<RRFlwZhh}vg*<V/%{N86Mh-K5%hxHe,}Op6#T@Q>PN(VGIi9v](`~IT%FRo9JD34%[pkySN&0l~%p')A1A6>&}MB3|Yjr^cLf*@B5kY1e|{gO.9HlZI&0y8G=ohOB6fW)AN-q/Y2+aln'j.H^2@]O1bo;QE#^9cSbWaI@(qsSpyNi>:O}i;$!p2:Dc.$amKh|L(LU^#Nlcx)xDds$x'X_8zC|#+Pa^Q'iZA]1DW:&!f0w8h#-n(yqKW0.HA9DNDd2O6Wa^-=e/FVT&6.gsY#Zyf:C0O.8T[81Ll!+"
,1.f/740,1.f/4096);
par={0.22f,0.253f,0.11f,864,1500};
}
}
namespace relay {
static Model network;
static Search<Model> player(network);
std::string opening(const Board& b){
if(b.used>26)return{};
int p=58;
std::string key=",";
for(int j=0;j<b.used;++j){
int mask=graph.open[p];
for(;mask;mask&=mask-1){
int d=__builtin_ctz(mask);
if(graph.id[p][d]==b.edges[j]){key+=char('0'+d);p+=jump[d];break;}
}
if(!mask)return{};
}
constexpr std::string_view lines=",=6,002=7,003=56,005=32,006=1,2=3,233=5,23353=1717,23353171770766=5,3=6,363=4,364=11,3641135363=01717,365=4,36542=77,4=1,413=1,413135=5,41313552=2770,413135522770225=7665,41313552277022576650367223=65,416572360745=2,5=2,523=4,52346=11,524=77,5247753525=07171,525=4,6=5,60=5,61=47,614721=0,614722=3,61477=1,63=4,6342503=66,6343=6,6344=1,6345=2,64=3,6432=5,6433=6,6436=3,65=4,6541=3,6543=2,654320=2,6544=5,655=3,65535=7171,66=5,6653=2,66571=1,66572=5253,67=4,67421=47,67421472103=63,67423=4,6742341=72,67423436164665472727117=21,67424=3,6743=3,6747=21,6747211=6,674721163=605,674721163605572=461223,6747211636057=53123,674721163605753123566=12,6747211642=75,674721164613036145=7242,";
auto i=lines.find(key+"=");
if(i==lines.npos)return{};
i+=key.size()+1;
return std::string(lines.substr(i,lines.find(',',i)-i));
}
std::string decide(const Board& b,int side,bool firstTurn){
auto m=opening(b);
if(!m.empty())return m;
return player.play(b,side,firstTurn?775:160);
}
}
#ifndef RELAY_NO_MAIN
int main(){
using namespace relay;
std::ios::sync_with_stdio(false);std::cin.tie(nullptr);
int side,len;
if(!(std::cin>>side))return 0;
init(network,player.par);
Board b;
bool firstTurn=true;
std::string move;
while(std::cin>>len>>move){
if(move!="-"&&!b.play(move))return 1;
auto il=decide(b,side,firstTurn);
if(!b.play(il))return 2;
std::cout<<il<<std::endl;
firstTurn=false;
}
}
#endif
