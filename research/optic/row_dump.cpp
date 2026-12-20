// A forward-independent check of the inference decoder against NumPy.
#include "optic.hpp"
int main(int argc,char**argv) {
 if(argc!=2)return 1;
 Adapter a;a.load(argv[1]);if(!a.rank)return 2;
 int id;float row[8960];
 while(cin>>id){a.row(id,row);cout.write((char*)row,sizeof row);}
 return cout.good()?0:3;
}
