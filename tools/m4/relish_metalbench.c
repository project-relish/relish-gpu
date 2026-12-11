/* relish-metalbench: main for the relish-metal crate's check and benchmark (metal/src/bench.rs). MIT, Project Relish. */
#include <stdio.h>

int relish_metal_main(int argc, const char *const *argv);

int
main(int argc, char **argv)
{
   setvbuf(stdout, NULL, _IONBF, 0);
   return relish_metal_main(argc, (const char *const *)argv);
}
