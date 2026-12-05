mod mati32;
mod vec3u32;
mod vector;
use crate::mati32::Mat3x3I32 as Mat;
use crate::vec3u32::Vec3u32;
use crate::vector::Vector;

fn main() {
    let v1 = Vec3u32::new(1, 2, 3);
    let v2 = Vec3u32::new(2, 3, 4);
    let sum = v1.add(&v2);
    let mul = v1.dot_product(&v2);
    println!("v1: {v1}, v2: {v2}, v1+v2: {sum}");
    println!("v1: {v1}, v2: {v2}, v1+v2: {}", &v1 + &v2);
    println!("v1: {v1}, v2: {v2}, v1*v2: {mul}");
    println!("v1: {v1}, v2: {v2}, v1*v2: {}", &v1 * &v2);

    println!("3 * v1 = {}", 3 * v1);

    let data = [1, 2, 3, 4, 5, 6, 7, 8, 9];
    let m1 = Mat::new(data);
    println!("{}", m1);
    println!("{}", 3 * m1);
    let m2 = Mat::new([2; 9]);
    println!("{}", m1 + 3 * m2);

    // vector
    let v1 = Vector::new(1.0, 3);
    println!("v1: {}", v1);
    let v2 = Vector::from(vec![1.0, 2.0, 3.0]);
    println!("v1 + v2 = {}", v1 + v2);
}
