#pragma once

namespace pearl_geometry {
constexpr bool supported_scan_depth(int k) {
    switch(k){
        case 1024: case 1536: case 2048: case 2304: case 2560: case 3072: case 3840: case 4096: case 6144: case 8192: case 10240: case 12288: case 13312: case 14336:
        case 16384: case 18432: case 20480: case 24576: case 27648: case 32768: case 36864: case 46080: case 49152:
            return true;
        default:
            return false;
    }
}
}
