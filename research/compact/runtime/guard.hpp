#pragma once
#include <array>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
// Strict input coverage is an opt-in deployment mode. Check IDs before submission.
struct Guard {
    bool active=false;
    std::array<unsigned char,32768> bits{};
    explicit Guard(const char *file) {
        const char* p=std::getenv("PLE_GUARD");
        if (!p && std::strstr(file,"reserved"))throw std::runtime_error("Missing PLE_GUARD");
        if(!p)return;
        std::ifstream f(p,std::ios::binary);
        if(!f.read((char*)bits.data(),bits.size()) || f.peek()!=EOF)
            throw std::runtime_error("Invalid PLE_GUARD");
        active=true;
    }
    bool allows(int token)const{
        return !active || (token>=0&&token<262144&&((bits[token/8]>>(token%8))&1));
    }
    bool accepts(const int* ids,int n)const{
        for(int i=0;i<n;i++)if(!allows(ids[i]))return false;
        return true;
    }
};
