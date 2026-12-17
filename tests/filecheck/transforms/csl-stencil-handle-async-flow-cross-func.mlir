// RUN: xdsl-opt %s -p "csl-stencil-handle-async-flow{task_ids=8}" --print-op-generic | xdsl-opt | filecheck %s

// Values defined before an apply but used after it must not leak across the split functions:
// allocs are hoisted (%acc), other values are passed through a csl var (%q).

"csl_wrapper.module"() <{width = 3 : i16, height = 3 : i16, params = [], program_name = "f", target = "wse3"}> ({
^bb0(%0: i16, %1: i16, %2: i16, %3: i16):
  "csl_wrapper.yield"() <{fields = []}> : () -> ()
}, {
^bb1(%5: i16, %6: i16):
  %a = memref.alloc() : memref<4xf32>
  %b = memref.alloc() : memref<4xf32>
  csl.func @f() {
    %lb = arith.constant 0 : index
    %ub = arith.constant 10 : index
    %st = arith.constant 1 : index
    %acc = memref.alloc() : memref<4xf32>
    %r0, %r1 = scf.for %i = %lb to %ub step %st iter_args(%p = %a, %q = %b) -> (memref<4xf32>, memref<4xf32>) {
      "csl_stencil.apply"(%p, %acc) <{num_chunks = 1 : i64, operandSegmentSizes = array<i32: 1, 1, 0, 0, 0>, swaps = [#csl_stencil.exchange<to [-1, 0]>], topo = #dmp.topo<3x3>}> ({
      ^bb2(%r: memref<1x4xf32>, %o: index, %ac: memref<4xf32>):
        "csl_stencil.yield"(%ac) : (memref<4xf32>) -> ()
      }, {
      ^bb3(%x: memref<4xf32>, %ac2: memref<4xf32>):
        "csl_stencil.yield"() : () -> ()
      }) : (memref<4xf32>, memref<4xf32>) -> ()
      "csl_stencil.apply"(%q, %acc) <{num_chunks = 1 : i64, operandSegmentSizes = array<i32: 1, 1, 0, 0, 0>, swaps = [#csl_stencil.exchange<to [-1, 0]>], topo = #dmp.topo<3x3>}> ({
      ^bb2(%r: memref<1x4xf32>, %o: index, %ac: memref<4xf32>):
        "csl_stencil.yield"(%ac) : (memref<4xf32>) -> ()
      }, {
      ^bb3(%x: memref<4xf32>, %ac2: memref<4xf32>):
        "csl_stencil.yield"() : () -> ()
      }) : (memref<4xf32>, memref<4xf32>) -> ()
      scf.yield %q, %p : memref<4xf32>, memref<4xf32>
    }
    csl.return
  }
  "csl_wrapper.yield"() <{fields = []}> : () -> ()
}) : () -> ()

// CHECK:         %var1 = csl.variable() : !csl.var<memref<4xf32>>
// CHECK-NEXT:    %acc = memref.alloc() : memref<4xf32>
// CHECK-NEXT:    csl.func @f() {
// CHECK-NOT:       memref.alloc
// CHECK:         %var1_bdy = csl.variable() : !csl.var<memref<4xf32>>
// CHECK-NEXT:    csl.func @for_body0() {
// CHECK:           %var1_bdy_1 = csl.load_var(%var1 : !csl.var<memref<4xf32>>) : memref<4xf32>
// CHECK-NEXT:      csl.store_var %var1_bdy : !csl.var<memref<4xf32>> = %var1_bdy_1 : memref<4xf32>
// CHECK-NEXT:      csl_stencil.apply(%var0_bdy : memref<4xf32>, %acc : memref<4xf32>)
// CHECK:         csl.func @step0() {
// CHECK-NEXT:      %var1_bdy_2 = csl.load_var(%var1_bdy : !csl.var<memref<4xf32>>) : memref<4xf32>
// CHECK-NEXT:      csl_stencil.apply(%var1_bdy_2 : memref<4xf32>, %acc : memref<4xf32>)
