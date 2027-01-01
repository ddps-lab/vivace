"""Compact live IDs while preserving CPython 3.12 integer-set iteration order.

The integer-only probing/resize rules follow CPython 3.12 setobject.c:
https://github.com/python/cpython/blob/v3.12.3/Objects/setobject.c
No Python object addresses, pickle reconstruction, or reordered iteration.
"""
import array
import sys


class IntSet:
    __slots__=('table','used','fill')
    def __init__(self):
        if sys.implementation.name!='cpython' or sys.version_info[:2]!=(3,12):
            raise RuntimeError('Bounded generator live sets require verified CPython 3.12 iteration rules')
        self.table=array.array('i',[0])*8;self.used=self.fill=0

    def __len__(self):return self.used

    def __iter__(self):
        for value in self.table:
            if value>0:yield value-1

    def _locate(self,value):
        mask=len(self.table)-1;index=value&mask;perturb=value;free=None;encoded=value+1
        while True:
            stop=index+10 if index+9<=mask else index+1
            for position in range(index,stop):
                entry=self.table[position]
                if entry==0:return position,free,False
                if entry==encoded:return position,None,True
                if entry==-1:free=position
            perturb>>=5;index=(index*5+1+perturb)&mask

    def add(self,value):
        if not 0<=value<2**31-1:raise OverflowError('Live ID exceeds signed compact storage')
        position,free,found=self._locate(value)
        if found:return
        if free is not None:
            self.table[free]=value+1;self.used+=1;return
        self.table[position]=value+1;self.used+=1;self.fill+=1
        if self.fill*5>=(len(self.table)-1)*3:
            minimum=self.used*(2 if self.used>50000 else 4);size=8
            while size<=minimum:size*=2
            if size==len(self.table)==8 and self.fill==self.used:return
            old=self.table;self.table=array.array('i',[0])*size;self.fill=self.used
            for entry in old:
                if entry>0:
                    position,_,found=self._locate(entry-1)
                    assert not found
                    self.table[position]=entry

    def discard(self,value):
        if not 0<=value<2**31-1:return
        position,_,found=self._locate(value)
        if found:self.table[position]=-1;self.used-=1

    def __contains__(self,value):
        return 0<=value<2**31-1 and self._locate(value)[2]


class DenseSets:
    """Dense nonnegative outer keys; inner set probing/order is unchanged."""
    __slots__=('sets',)
    def __init__(self):self.sets=[]
    def __getitem__(self,key):
        if key<0:raise IndexError(key)
        if key>=len(self.sets):self.sets.extend([None]*(key+1-len(self.sets)))
        if self.sets[key]is None:self.sets[key]=IntSet()
        return self.sets[key]
    def get(self,key,default=None):
        return self.sets[key]if 0<=key<len(self.sets)and self.sets[key]is not None else default


class CurrentRows:
    """One current row uses four bytes; split application rows retain list order."""
    __slots__=('single','multiple')
    def __init__(self,count):
        self.single=array.array('i',range(count));self.multiple={}
    def __len__(self):return len(self.single)
    def __getitem__(self,key):
        value=self.single[key]
        return (value,)if value>=0 else self.multiple[key]
    def __setitem__(self,key,values):
        if len(values)==1:
            self.single[key]=values[0];self.multiple.pop(key,None)
        else:
            self.single[key]=-1;self.multiple[key]=array.array('i',values)
    def append(self,values):
        key=len(self.single);self.single.append(-1);self[key]=values
