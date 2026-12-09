use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use my_math::{
    dense::Linear,
    function::{cross_entropy, one_hot, softmax},
    relu::ReLU,
    tensor::Tensor,
};

const BASE_URL: &str = "https://storage.googleapis.com/cvdf-datasets/mnist";
const FILES: [&str; 4] = [
    "train-images-idx3-ubyte",
    "train-labels-idx1-ubyte",
    "t10k-images-idx3-ubyte",
    "t10k-labels-idx1-ubyte",
];

fn ensure_mnist_data(dir: &Path) -> PathBuf {
    fs::create_dir_all(dir).expect("failed to create data directory");
    for name in FILES {
        let file_path = dir.join(name);
        if file_path.exists() {
            continue;
        }
        let gz_path = dir.join(format!("{name}.gz"));
        let url = format!("{BASE_URL}/{name}.gz");
        println!("Downloading {url} ...");
        let status = Command::new("curl")
            .args(["-fSL", &url, "-o"])
            .arg(&gz_path)
            .status()
            .expect("failed to execute curl");
        assert!(status.success(), "failed to download {url}");

        let status = Command::new("gzip")
            .arg("-df")
            .arg(&gz_path)
            .status()
            .expect("failed to execute gzip");
        assert!(status.success(), "failed to decompress {:?}", gz_path);
    }
    dir.to_path_buf()
}

fn read_u32_be(bytes: &[u8], offset: usize) -> u32 {
    u32::from_be_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

fn load_images(path: &Path) -> (Vec<f32>, usize, usize) {
    let bytes = fs::read(path).expect("failed to read image file");
    let magic = read_u32_be(&bytes, 0);
    assert_eq!(magic, 2051, "invalid image file magic number");
    let count = read_u32_be(&bytes, 4) as usize;
    let rows = read_u32_be(&bytes, 8) as usize;
    let cols = read_u32_be(&bytes, 12) as usize;
    let dim = rows * cols;
    assert_eq!(bytes.len(), 16 + count * dim);

    let data = bytes[16..].iter().map(|&b| b as f32 / 255.0).collect();
    (data, count, dim)
}

fn load_labels(path: &Path) -> Vec<usize> {
    let bytes = fs::read(path).expect("failed to read label file");
    let magic = read_u32_be(&bytes, 0);
    assert_eq!(magic, 2049, "invalid label file magic number");
    let count = read_u32_be(&bytes, 4) as usize;
    assert_eq!(bytes.len(), 8 + count);

    bytes[8..].iter().map(|&b| b as usize).collect()
}

fn make_batch(
    images: &[f32],
    labels: &[usize],
    indices: &[usize],
    dim: usize,
) -> (Tensor, Vec<usize>) {
    let batch_size = indices.len();
    let mut batch_x = Vec::with_capacity(batch_size * dim);
    let mut batch_y = Vec::with_capacity(batch_size);

    for &idx in indices {
        let start = idx * dim;
        batch_x.extend_from_slice(&images[start..start + dim]);
        batch_y.push(labels[idx]);
    }

    (Tensor::new(batch_x, vec![batch_size, dim]), batch_y)
}

fn shuffle(indices: &mut [usize]) {
    for i in (1..indices.len()).rev() {
        let j = rand::random_range(0..=i);
        indices.swap(i, j);
    }
}

fn argmax(row: &[f32]) -> usize {
    row.iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(idx, _)| idx)
        .unwrap()
}

fn evaluate(
    layer1: &mut Linear,
    relu1: &mut ReLU,
    layer2: &mut Linear,
    images: &[f32],
    labels: &[usize],
    dim: usize,
) -> (f32, f32) {
    let total = labels.len();
    let eval_batch = 256;
    let indices: Vec<usize> = (0..total).collect();
    let mut total_loss = 0.0;
    let mut correct = 0usize;

    for chunk in indices.chunks(eval_batch) {
        let (x, y_idx) = make_batch(images, labels, chunk, dim);
        let y_oh = one_hot(&y_idx, 10);

        let a1 = relu1.forward(&layer1.forward(&x));
        let probs = softmax(&layer2.forward(&a1));

        total_loss += cross_entropy(&y_oh, &probs) * (chunk.len() as f32);
        for (row, &target) in probs.data().chunks(10).zip(&y_idx) {
            if argmax(row) == target {
                correct += 1;
            }
        }
    }

    (total_loss / total as f32, correct as f32 / total as f32)
}

fn print_ascii_digit(pixels: &[f32]) {
    for r in 0..28 {
        let mut line = String::with_capacity(56);
        for c in 0..28 {
            let v = pixels[r * 28 + c];
            let ch = if v > 0.75 {
                "██"
            } else if v > 0.4 {
                "▓▓"
            } else if v > 0.15 {
                "░░"
            } else {
                "  "
            };
            line.push_str(ch);
        }
        if line.trim().is_empty() {
            continue;
        }
        println!("{line}");
    }
}

fn main() {
    #[cfg(debug_assertions)]
    println!(
        "Note: running in debug mode (matrix multiplication will be slow). Recommended:\n  cargo run --release --example mnist\n"
    );

    let data_dir = ensure_mnist_data(Path::new("data/mnist"));
    println!("Loading MNIST dataset...");
    let (train_images, train_count, dim) = load_images(&data_dir.join("train-images-idx3-ubyte"));
    let train_labels = load_labels(&data_dir.join("train-labels-idx1-ubyte"));
    let (test_images, test_count, _) = load_images(&data_dir.join("t10k-images-idx3-ubyte"));
    let test_labels = load_labels(&data_dir.join("t10k-labels-idx1-ubyte"));
    println!(
        "Loaded: {} train samples, {} test samples, input_dim={}\n",
        train_count, test_count, dim
    );

    // Build 2-layer MLP: 784 -> 64 (ReLU) -> 10 (Softmax)
    let mut layer1 = Linear::new(dim, 64);
    let mut relu1 = ReLU::new();
    let mut layer2 = Linear::new(64, 10);

    let epochs = 5;
    let batch_size = 64;
    let lr = 0.1;
    let mut indices: Vec<usize> = (0..train_count).collect();

    let (init_loss, init_acc) = evaluate(
        &mut layer1,
        &mut relu1,
        &mut layer2,
        &test_images,
        &test_labels,
        dim,
    );
    println!(
        "Initial | test_loss: {:.4} | test_acc: {:.2}%",
        init_loss,
        init_acc * 100.0
    );

    for epoch in 1..=epochs {
        let start = Instant::now();
        shuffle(&mut indices);

        let mut running_loss = 0.0;
        for (step, chunk) in indices.chunks(batch_size).enumerate() {
            let (x_batch, y_idx) = make_batch(&train_images, &train_labels, chunk, dim);
            let y_oh = one_hot(&y_idx, 10);

            // Forward pass
            let z1 = layer1.forward(&x_batch);
            let a1 = relu1.forward(&z1);
            let logits = layer2.forward(&a1);
            let probs = softmax(&logits);

            let loss = cross_entropy(&y_oh, &probs);
            running_loss += loss * (chunk.len() as f32);

            // Backward pass: combined Softmax + CrossEntropy gradient
            let n = chunk.len() as f32;
            let grad_logits = (1.0 / n) * &(&probs - &y_oh);
            let grad_a1 = layer2.backward(&grad_logits);
            let grad_z1 = relu1.backward(&grad_a1);
            layer1.backward(&grad_z1);

            // Parameter update
            layer2.update_weights(lr);
            layer1.update_weights(lr);

            if (step + 1) % 300 == 0 {
                println!(
                    "  Epoch {epoch}/{epochs} | Step {:3}/{} | batch_loss: {:.4}",
                    step + 1,
                    train_count.div_ceil(batch_size),
                    loss
                );
            }
        }

        let train_loss = running_loss / train_count as f32;
        let (test_loss, test_acc) = evaluate(
            &mut layer1,
            &mut relu1,
            &mut layer2,
            &test_images,
            &test_labels,
            dim,
        );
        println!(
            "=> Epoch {epoch}/{epochs} ({:.2}s) | train_loss: {:.4} | test_loss: {:.4} | test_acc: {:.2}%\n",
            start.elapsed().as_secs_f32(),
            train_loss,
            test_loss,
            test_acc * 100.0
        );
    }

    // Sample 3 random digits from test set to visualize predictions
    println!("=== Sample Test Predictions ===");
    for _ in 0..3 {
        let idx = rand::random_range(0..test_count);
        let (x_sample, _) = make_batch(&test_images, &test_labels, &[idx], dim);
        let probs = softmax(&layer2.forward(&relu1.forward(&layer1.forward(&x_sample))));
        let pred = argmax(probs.data());
        let conf = probs.data()[pred] * 100.0;

        println!(
            "\nSample #{idx} | label: {} | predicted: {} (confidence {:.1}%)",
            test_labels[idx], pred, conf
        );
        print_ascii_digit(x_sample.data());
    }
}
