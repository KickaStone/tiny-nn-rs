use my_math::{dense::Linear, tensor::Tensor};

fn mse(e: &Tensor) -> f32 {
    let t: f32 = e.data.iter().map(|x| x * x).sum();
    t / (e.data.len() as f32)
}

fn main() {
    // 目标映射 (3 维输入 -> 2 维输出，带偏置):
    // y0 =  2.0 * x0 - 1.0 * x1 + 0.5 * x2 + 1.0
    // y1 = -1.0 * x0 + 3.0 * x1 + 0.0 * x2 + 2.0

    // 4 个训练样本，shape = [4, 3] (batch_size=4, input_size=3)
    let x = Tensor::new(
        vec![
            1.0, 0.0, 0.0, // 样本 0
            0.0, 1.0, 0.0, // 样本 1
            0.0, 0.0, 1.0, // 样本 2
            1.0, 1.0, 1.0, // 样本 3
        ],
        vec![4, 3],
    );

    // 对应的目标输出，shape = [4, 2] (batch_size=4, output_size=2)
    let y = Tensor::new(
        vec![
            3.0, 1.0, // 样本 0
            0.0, 5.0, // 样本 1
            1.5, 2.0, // 样本 2
            2.5, 4.0, // 样本 3
        ],
        vec![4, 2],
    );

    // 串联两层多维 Linear: 3 -> 4 -> 2（同时验证多层反向传播梯度传递）
    let mut layer1 = Linear::new(3, 4);
    let mut layer2 = Linear::new(4, 2);
    let lr = 0.02;

    for step in 0..=500 {
        // 前向传播: [4, 3] -> [4, 4] -> [4, 2]
        let h = layer1.forward(&x);
        let pred = layer2.forward(&h);

        let error = &pred - &y;
        if step % 100 == 0 {
            println!("Step {:3} | mse: {:.6}", step, mse(&error));
        }

        // 反向传播: dL/d(pred) = (2 / N) * (pred - y)
        let n = error.data.len() as f32;
        let grad_out = (2.0 / n) * &error;
        let grad_h = layer2.backward(&grad_out);
        layer1.backward(&grad_h);

        layer2.update_weights(lr);
        layer1.update_weights(lr);
    }

    println!("\n训练集最终预测: {}", layer2.forward(&layer1.forward(&x)));
    println!("训练集真实标签: {}", y);

    // 用未见过的测试样本验证学到的规律: x = [2.0, -1.0, 2.0]
    // 理论值: y0 = 2*2 - (-1) + 0.5*2 + 1 = 7.0, y1 = -2 + 3*(-1) + 2 = -3.0
    let x_test = Tensor::new(vec![2.0, -1.0, 2.0], vec![1, 3]);
    let y_test_pred = layer2.forward(&layer1.forward(&x_test));
    println!("\n新样本 [2, -1, 2] 预测结果: {} (期望接近 [7.0, -3.0])", y_test_pred);
}
