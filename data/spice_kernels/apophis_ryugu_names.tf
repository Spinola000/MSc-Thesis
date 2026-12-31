KPL/FK

Body name to NAIF ID mapping for the Horizons small-body SPKs of Apophis and Ryugu
==================================================================================

   The SPICE built-in names APOPHIS and RYUGU map to the old small-body IDs 2099942 and
   2162173, while the Horizons SPKs in this folder (20099942-Apophis.bsp, orbit solution
   JPL#220, and 20162173-Ryugu.bsp, orbit solution JPL#270, both downloaded 2026-11-24) use
   the current 8-digit IDs. Name mappings in the kernel pool take precedence over the
   built-in ones, so with this kernel loaded the names Apophis and Ryugu resolve to the
   bodies in these SPKs.

\begindata

   NAIF_BODY_NAME += ( 'APOPHIS', 'RYUGU' )
   NAIF_BODY_CODE += ( 20099942,  20162173 )

\begintext
