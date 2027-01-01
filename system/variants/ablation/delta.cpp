// One open-addressed timestamp index and one array of deltas per reducer.
// The order in which whole messages arrive is immaterial.
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>
using I=std::int64_t;
using U=std::uint64_t;
using Z=__int128_t;
struct Entry { I time, active; Z amount; };
static_assert(sizeof(Entry)==32);
struct State {
 std::vector<Entry> e;
 std::vector<std::uint32_t> index;
 U rows=0;
 State(): index(256,0) {}
 static U mix(U t) noexcept {t=(t^(t>>30))*0xbf58476d1ce4e5b9ULL;t=(t^(t>>27))*0x94d049bb133111ebULL;return t^(t>>31);}
 std::size_t slot(I t)const{
    const auto m=index.size()-1;
    std::size_t i=mix(t)&m;
    while(index[i] && e[index[i]-1].time!=t)i=(i+1)&m;
    return i;
 }
 void add(I t, I dn,Z da){
    if ((e.size()+1)*10>index.size()*7){
        index.assign(2*index.size(),0);
        for (std::size_t k=0;k<e.size();k++) index[slot(e[k].time)]=static_cast<std::uint32_t>(k+1);
    }
    auto i=slot(t);
    if(!index[i]){
        if (e.size()>=std::numeric_limits<std::uint32_t>::max()-1)throw std::overflow_error("too many distinct endpoints");
        e.push_back({t,dn,da});index[i]=static_cast<std::uint32_t>(e.size());
    }else{
        Entry& r=e[index[i]-1];
        r.active+=dn;r.amount+=da;
    }
 }
};
extern "C" {
 State* create_accumulator(){try{return new State;}catch(...){return nullptr;}}
 void free_accumulator(State* s){delete s;}
 U points(State* s){return s->e.size();}
 U entry_capacity(State* s){return s->e.capacity();}
 U index_capacity(State* s){return s->index.capacity();}
 int ingest(State* s,const I* begins,const I* ends,const I* prices,U n){
   if(!s || (s->rows+n)>static_cast<U>(std::numeric_limits<I>::max()))return -2;
   try{
     for(U i=0;i<n;i++){
       if(begins[i]>=ends[i])return -3;
       s->add(begins[i],1,Z(prices[i]));
       s->add(ends[i],-1,-Z(prices[i]));
     }
     s->rows+=n;
     return 1;
   }catch(...){return -4;}
 }
 int finish_max(State* s,I* result){
   try{
      std::vector<std::uint32_t>().swap(s->index);
      std::sort(s->e.begin(),s->e.end(),[](const Entry& a,const Entry& b){return a.time<b.time;});
      I count=0; Z sum=0; Z best=0;bool any=false;
      for (const auto& x:s->e){
         count+=x.active;sum+=x.amount;
         if(count<0 || (!count && sum))return -5;
         if (count && (!any || sum>best)) {any=true;best=sum;}
      }
      if(count||sum)return -6;
      if(!any)return 0;
      if(best>std::numeric_limits<I>::max()||best<std::numeric_limits<I>::min())return -7;
      *result=I(best);return 1;
   }catch(...){return -8;}
 }
}
