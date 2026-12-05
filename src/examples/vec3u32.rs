pub struct Vec3u32 {
    pub x: u32,
    pub y: u32,
    pub z: u32,
}

impl std::fmt::Display for Vec3u32 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "({}, {}, {})", self.x, self.y, self.z)
    }
}

impl std::ops::Add for &Vec3u32 {
    type Output = Vec3u32;

    fn add(self, rhs: Self) -> Self::Output {
        Vec3u32::new(self.x + rhs.x, self.y + rhs.y, self.z + rhs.z)
    }
}

impl std::ops::Mul for &Vec3u32 {
    type Output = u32;

    fn mul(self, rhs: Self) -> Self::Output {
        self.x * rhs.x + self.y * rhs.y + self.z * rhs.z
    }
}

impl std::ops::Mul<Vec3u32> for u32 {
    type Output = Vec3u32;

    fn mul(self, rhs: Vec3u32) -> Vec3u32 {
        Vec3u32::new(self * rhs.x, self * rhs.y, self * rhs.z)
    }
}

impl Vec3u32 {
    pub fn new(x: u32, y: u32, z: u32) -> Self {
        Self { x, y, z }
    }

    pub fn add(&self, v: &Self) -> Self {
        Self::new(self.x + v.x, self.y + v.y, self.z + v.z)
    }

    pub fn dot_product(&self, v: &Self) -> u32 {
        self.x * v.x + self.y * v.y + self.z * v.z
    }
}

#[cfg(test)]
mod tests {
    use super::Vec3u32;

    #[test]
    fn addition_sums_matching_components() {
        let a = Vec3u32::new(2, 0, 5);
        let b = Vec3u32::new(7, 3, 4);
        for sum in [a.add(&b), &a + &b] {
            assert_eq!((sum.x, sum.y, sum.z), (9, 3, 9));
        }
    }

    #[test]
    fn multiplication_uses_matching_components() {
        let a = Vec3u32::new(2, 0, 5);
        let b = Vec3u32::new(7, 3, 4);
        for product in [a.dot_product(&b), &a * &b] {
            assert_eq!(product, 34);
        }
    }

    #[test]
    fn scalar_multiplies_each_component() {
        let scaled = 3 * Vec3u32::new(2, 0, 5);
        assert_eq!((scaled.x, scaled.y, scaled.z), (6, 0, 15));
    }

    #[test]
    fn display_lists_coordinates_in_order() {
        assert_eq!(Vec3u32::new(2, 0, 5).to_string(), "(2, 0, 5)");
    }
}
