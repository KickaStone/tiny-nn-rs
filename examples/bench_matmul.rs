use std::hint::black_box;
use std::time::Instant;

use my_math::tensor::Tensor;

/// v0: Original naive `row -> col -> inner` loop
fn matmul_v0_naive(left: &Tensor, right: &Tensor) -> Tensor {
    let (left_rows, left_cols) = (left.shape()[0], left.shape()[1]);
    let right_cols = right.shape()[1];
    let mut result = Tensor::zero(vec![left_rows, right_cols]);

    for row in 0..left_rows {
        for col in 0..right_cols {
            for inner in 0..left_cols {
                result.data_mut()[row * right_cols + col] +=
                    left.data()[row * left_cols + inner] * right.data()[inner * right_cols + col];
            }
        }
    }
    result
}

/// v1: Reordered `row -> inner -> col` with slice iterators (contiguous + auto-vectorized)
fn matmul_v1_reordered(left: &Tensor, right: &Tensor) -> Tensor {
    let (left_rows, left_cols) = (left.shape()[0], left.shape()[1]);
    let right_cols = right.shape()[1];
    let mut result = Tensor::zero(vec![left_rows, right_cols]);

    for (left_row, out_row) in left
        .data()
        .chunks_exact(left_cols)
        .zip(result.data_mut().chunks_exact_mut(right_cols))
    {
        for (&a, right_row) in left_row.iter().zip(right.data().chunks_exact(right_cols)) {
            for (out, &b) in out_row.iter_mut().zip(right_row.iter()) {
                *out += a * b;
            }
        }
    }
    result
}

/// v2: 4-row blocked `row_block(4) -> inner -> col` (reuses `right_row` 4x in registers/L1)
fn matmul_v2_blocked4(left: &Tensor, right: &Tensor) -> Tensor {
    let (left_rows, left_cols) = (left.shape()[0], left.shape()[1]);
    let right_cols = right.shape()[1];
    let mut result = Tensor::zero(vec![left_rows, right_cols]);

    let left_chunks = left.data().chunks_exact(4 * left_cols);
    let out_chunks = result.data_mut().chunks_exact_mut(4 * right_cols);
    let rem_left = left_chunks.remainder();

    for (l_block, o_block) in left_chunks.zip(out_chunks) {
        let (l0, rest) = l_block.split_at(left_cols);
        let (l1, rest) = rest.split_at(left_cols);
        let (l2, l3) = rest.split_at(left_cols);

        let (o0, rest) = o_block.split_at_mut(right_cols);
        let (o1, rest) = rest.split_at_mut(right_cols);
        let (o2, o3) = rest.split_at_mut(right_cols);

        for (k, right_row) in right.data().chunks_exact(right_cols).enumerate() {
            let a0 = l0[k];
            let a1 = l1[k];
            let a2 = l2[k];
            let a3 = l3[k];
            for c in 0..right_cols {
                let b = right_row[c];
                o0[c] += a0 * b;
                o1[c] += a1 * b;
                o2[c] += a2 * b;
                o3[c] += a3 * b;
            }
        }
    }

    let processed_rows = (left_rows / 4) * 4;
    let rem_out = &mut result.data_mut()[processed_rows * right_cols..];
    for (left_row, out_row) in rem_left
        .chunks_exact(left_cols)
        .zip(rem_out.chunks_exact_mut(right_cols))
    {
        for (&a, right_row) in left_row.iter().zip(right.data().chunks_exact(right_cols)) {
            for (out, &b) in out_row.iter_mut().zip(right_row.iter()) {
                *out += a * b;
            }
        }
    }

    result
}

/// Current library implementation, called directly so the benchmark always tracks it
fn matmul_current(left: &Tensor, right: &Tensor) -> Tensor {
    left.mul_mat(right)
}

fn max_abs_diff(a: &Tensor, b: &Tensor) -> f32 {
    a.data()
        .iter()
        .zip(b.data())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn bench_case(name: &str, m: usize, k: usize, n: usize, iters: usize) {
    let a = Tensor::rand(vec![m, k]);
    let b = Tensor::rand(vec![k, n]);

    // Warmup & correctness check
    let ref_out = matmul_v0_naive(&a, &b);
    let out_v1 = matmul_v1_reordered(&a, &b);
    let out_v2 = matmul_v2_blocked4(&a, &b);
    let out_current = matmul_current(&a, &b);
    assert!(
        max_abs_diff(&ref_out, &out_v1) < 1e-3,
        "v1 mismatch: {}",
        max_abs_diff(&ref_out, &out_v1)
    );
    assert!(
        max_abs_diff(&ref_out, &out_v2) < 1e-3,
        "v2 mismatch: {}",
        max_abs_diff(&ref_out, &out_v2)
    );
    assert!(
        max_abs_diff(&ref_out, &out_current) < 1e-3,
        "current mismatch: {}",
        max_abs_diff(&ref_out, &out_current)
    );

    let t0 = Instant::now();
    for _ in 0..iters {
        black_box(matmul_v0_naive(black_box(&a), black_box(&b)));
    }
    let d0 = t0.elapsed().as_secs_f64() / iters as f64;

    let t1 = Instant::now();
    for _ in 0..iters {
        black_box(matmul_v1_reordered(black_box(&a), black_box(&b)));
    }
    let d1 = t1.elapsed().as_secs_f64() / iters as f64;

    let t2 = Instant::now();
    for _ in 0..iters {
        black_box(matmul_v2_blocked4(black_box(&a), black_box(&b)));
    }
    let d2 = t2.elapsed().as_secs_f64() / iters as f64;

    let t3 = Instant::now();
    for _ in 0..iters {
        black_box(matmul_current(black_box(&a), black_box(&b)));
    }
    let d3 = t3.elapsed().as_secs_f64() / iters as f64;

    let gflops = |sec: f64| (2.0 * m as f64 * k as f64 * n as f64) / sec / 1e9;

    println!("Case: {name} ([{m}x{k}] * [{k}x{n}], {iters} runs)");
    println!(
        "  v0 naive (i-j-k)     : {:8.3} ms | {:6.2} GFLOPS | 1.00x",
        d0 * 1e3,
        gflops(d0)
    );
    println!(
        "  v1 reordered (i-k-j) : {:8.3} ms | {:6.2} GFLOPS | {:.2}x faster",
        d1 * 1e3,
        gflops(d1),
        d0 / d1
    );
    println!(
        "  v2 4-row blocked     : {:8.3} ms | {:6.2} GFLOPS | {:.2}x faster",
        d2 * 1e3,
        gflops(d2),
        d0 / d2
    );
    println!(
        "  current (mul_mat)    : {:8.3} ms | {:6.2} GFLOPS | {:.2}x faster\n",
        d3 * 1e3,
        gflops(d3),
        d0 / d3
    );
}

fn main() {
    println!("=== Matrix Multiplication Benchmark (Release) ===\n");
    bench_case("MNIST Forward  ", 64, 784, 64, 500);
    bench_case("MNIST Backward ", 784, 64, 64, 500);
    bench_case("Square Medium  ", 256, 256, 256, 100);
    bench_case("Square Large   ", 512, 512, 512, 20);
}
