# Project Relish: the driver's shader path without a GPU (build-offline.sh copies this folder into its own Mesa tree)
relish_offline = executable(
  'relish-offline',
  ['relish_offline.c', 'fake_iokit.c', 'relish_renderonly.c'],
  include_directories : [inc_include, inc_src, inc_gallium, inc_gallium_aux, inc_gallium_drivers, inc_freedreno,
                         include_directories(get_option('tu-darwin-abi-dir'))],
  c_args : ['-DRELISH_OFFLINE=1'],
  link_with : [libgallium],
  dependencies : [driver_freedreno, idep_nir, idep_air, idep_mesautil, dep_thread,
                  dependency('appleframeworks', modules : ['CoreFoundation'])],
  install : false,
)

# the Rust side against the same device (metal/src/smoke.rs); build-offline.sh puts the library here
relish_smoke = executable(
  'relish-smoke',
  ['smoke_main.c', 'fake_iokit.c', 'relish_gallium.c', 'relish_surface.c', 'relish_renderonly.c'],
  include_directories : [inc_include, inc_src, inc_gallium, inc_gallium_aux, inc_gallium_drivers, inc_freedreno,
                         include_directories(get_option('tu-darwin-abi-dir'))],
  link_with : [libgallium],
  c_args : ['-DRELISH_OFFLINE=1'],
  link_args : [meson.current_source_dir() / 'librelish_metal.a', '-liconv', '-framework', 'IOSurface', '-framework', 'CoreFoundation'],
  link_depends : files('librelish_metal.a'),
  dependencies : [driver_freedreno, idep_nir, idep_air, idep_mesautil, dep_thread],
  install : false,
)
