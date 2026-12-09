use my_math::{dense::Linear, tensor::Tensor};

fn mse(e: &Tensor) -> f32 {
    let t: f32 = e.data().iter().map(|x| x * x).sum();
    let n = e.data().len() as f32;
    t / n
}

fn main() {
    println!("your NN starts here!");

    let x = Tensor::new(vec![1., 2.], vec![2, 1]);
    println!("x: {}", x);
    let y = Tensor::new(vec![2., 4.], vec![2, 1]);
    println!("y: {}", y);
    let mut layer = Linear::new(1, 1);
    let lr = 0.1;

    for i in 0..10 {
        println!("\nStep {}", i);

        let pred = layer.forward(&x);
        println!("xW : {}", pred);

        let error = &pred - &y;
        println!("E: {}", error);
        let n = error.data().len() as f32;

        println!("mse : {}", mse(&error));

        layer.backward(&((2.0 / n) * &error));
        layer.update_weights(lr);
    }
    println!("Final prediction: {}", layer.forward(&x));
}
