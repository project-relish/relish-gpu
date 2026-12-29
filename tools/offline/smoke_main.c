/* relish-smoke FOLDER: metal/src/smoke.rs with the compiled tests of FOLDER. Copyright 2026 Project Relish. SPDX-License-Identifier: MIT */
#include <stdlib.h>
int relish_smoke_main(const char *dir);
int
main(int argc, char **argv)
{
   setenv("FD_DARWIN_SERVICE", "NativeAdrenoGpuPublished", 1);
   setenv("RELISH_NO_SHADER_CACHE", "1", 1);
   return relish_smoke_main(argc > 1 ? argv[1] : ".");
}
