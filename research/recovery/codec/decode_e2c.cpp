// Compile without OpenMP to keep conversion single-threaded.
#include "../../compact/runtime/e2c.hpp"
int main(int argc,char**argv) try {
    if(argc!=3){fprintf(stderr,"decode_e2c in.e2c out.gguf\n");return 2;}
    e2c::Image image(argv[1]);
    {
        e2c::FD out(open(argv[2],O_RDWR|O_CREAT|O_EXCL|O_CLOEXEC,0600));
        out.copy(image.src,0,e2c::page,image.h.end);
        image.decode(out);
    }
    image.verify(argv[2]);
    return 0;
} catch(const std::exception& e) {
    fprintf(stderr,"Conversion failed: %s\n",e.what());return 1;
}
