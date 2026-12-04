//! The voxel-to-world affine and small vector helpers.

/// A 4x4 voxel-to-world transform, row-major.
pub type Affine = [[f64; 4]; 4];

/// `numpy.allclose(a, b, rtol, atol)`: every `|a - b| <= atol + rtol * |b|`. NaN never
/// compares close, as in numpy.
pub fn allclose(a: &[f64], b: &[f64], rtol: f64, atol: f64) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(a, b)| (a - b).abs() <= atol + rtol * b.abs())
}

pub fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub fn scale(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

pub fn norm(a: [f64; 3]) -> f64 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}

pub fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// The identity transform.
pub const IDENTITY: Affine = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

pub type Mat3 = [[f64; 3]; 3];

/// `a @ b`.
pub fn multiply(a: &Affine, b: &Affine) -> Affine {
    std::array::from_fn(|r| std::array::from_fn(|c| (0..4).map(|k| a[r][k] * b[k][c]).sum()))
}

pub fn multiply3(a: &Mat3, b: &Mat3) -> Mat3 {
    std::array::from_fn(|r| std::array::from_fn(|c| (0..3).map(|k| a[r][k] * b[k][c]).sum()))
}

pub fn determinant3(m: &Mat3) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

/// The inverse of a 3x3 matrix; `None` if it is singular.
pub fn invert3(m: &Mat3) -> Option<Mat3> {
    let det = determinant3(m);
    if det == 0.0 || !det.is_finite() {
        return None;
    }
    let cofactor = |r: usize, c: usize| {
        let (r1, r2) = ((r + 1) % 3, (r + 2) % 3);
        let (c1, c2) = ((c + 1) % 3, (c + 2) % 3);
        m[r1][c1] * m[r2][c2] - m[r1][c2] * m[r2][c1]
    };
    Some(std::array::from_fn(|r| {
        std::array::from_fn(|c| cofactor(c, r) / det)
    }))
}

/// The rotation, zoom and shear part of an affine, and its translation
/// (`affines.to_matvec`).
pub fn to_matvec(affine: &Affine) -> (Mat3, [f64; 3]) {
    (
        std::array::from_fn(|r| std::array::from_fn(|c| affine[r][c])),
        [affine[0][3], affine[1][3], affine[2][3]],
    )
}

/// `affines.from_matvec`.
pub fn from_matvec(matrix: &Mat3, vector: [f64; 3]) -> Affine {
    let mut affine = IDENTITY;
    for r in 0..3 {
        affine[r][..3].copy_from_slice(&matrix[r]);
        affine[r][3] = vector[r];
    }
    affine
}

/// Returns the inverse of a standard affine (last row `[0, 0, 0, 1]`), or `None` if it is singular.
pub fn invert(affine: &Affine) -> Option<Affine> {
    let (matrix, vector) = to_matvec(affine);
    let inverse = invert3(&matrix)?;
    let moved: [f64; 3] =
        std::array::from_fn(|r| -(0..3).map(|c| inverse[r][c] * vector[c]).sum::<f64>());
    Some(from_matvec(&inverse, moved))
}

/// Transforms a 3D point by `affine` (`affines.apply_affine`).
pub fn apply(affine: &Affine, point: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|r| (0..3).map(|c| affine[r][c] * point[c]).sum::<f64>() + affine[r][3])
}

/// Voxel sizes: the lengths of the affine's first three columns (`affines.voxel_sizes`).
pub fn voxel_sizes(affine: &Affine) -> [f64; 3] {
    std::array::from_fn(|c| {
        (0..3)
            .map(|r| affine[r][c] * affine[r][c])
            .sum::<f64>()
            .sqrt()
    })
}

/// Builds nibabel's default affine (`volumeutils.shape_zoom_affine`): axes scaled by
/// `zooms`, the center voxel at the origin, and (when `x_flip` is true) the first axis
/// running right to left.
pub fn shape_zoom_affine(shape: &[usize], zooms: &[f64], x_flip: bool) -> Affine {
    let mut affine = IDENTITY;
    for (axis, row) in affine.iter_mut().enumerate().take(3) {
        let size = shape.get(axis).copied().unwrap_or(1) as f64;
        let mut zoom = zooms.get(axis).copied().unwrap_or(1.0);
        if axis == 0 && x_flip {
            zoom = -zoom;
        }
        row[axis] = zoom;
        row[3] = -((size - 1.0) / 2.0) * zoom;
    }
    affine
}

/// The rotation matrix of a quaternion `(w, x, y, z)` (`quaternions.quat2mat`).
pub fn quat_to_mat(q: [f64; 4]) -> Mat3 {
    let [w, x, y, z] = q;
    let norm = w * w + x * x + y * y + z * z;
    if norm < f64::EPSILON {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    let s = 2.0 / norm;
    let (xs, ys, zs) = (x * s, y * s, z * s);
    let (wx, wy, wz) = (w * xs, w * ys, w * zs);
    let (xx, xy, xz) = (x * xs, x * ys, x * zs);
    let (yy, yz, zz) = (y * ys, y * zs, z * zs);
    [
        [1.0 - (yy + zz), xy - wz, xz + wy],
        [xy + wz, 1.0 - (xx + zz), yz - wx],
        [xz - wy, yz + wx, 1.0 - (xx + yy)],
    ]
}

/// The nearest rotation to `m`: its polar factor, which is `U V^T` of its SVD. This is
/// how nibabel strips shears before taking a quaternion. `None` if `m` is singular.
pub fn nearest_rotation(m: &Mat3) -> Option<Mat3> {
    let mut x = *m;
    for _ in 0..100 {
        let inverse = invert3(&x)?;
        let next: Mat3 =
            std::array::from_fn(|r| std::array::from_fn(|c| 0.5 * (x[r][c] + inverse[c][r])));
        let change = (0..3)
            .flat_map(|r| (0..3).map(move |c| (r, c)))
            .map(|(r, c)| (next[r][c] - x[r][c]).abs())
            .fold(0.0, f64::max);
        x = next;
        if change < 1e-15 {
            break;
        }
    }
    Some(x)
}

/// The unit quaternion `(w, x, y, z)` with `w >= 0` of a rotation matrix
/// (`quaternions.mat2quat`).
pub fn mat_to_quat(r: &Mat3) -> [f64; 4] {
    let trace = r[0][0] + r[1][1] + r[2][2];
    let q = if trace > 0.0 {
        let s = (trace + 1.0).sqrt() * 2.0;
        [
            0.25 * s,
            (r[2][1] - r[1][2]) / s,
            (r[0][2] - r[2][0]) / s,
            (r[1][0] - r[0][1]) / s,
        ]
    } else if r[0][0] > r[1][1] && r[0][0] > r[2][2] {
        let s = (1.0 + r[0][0] - r[1][1] - r[2][2]).sqrt() * 2.0;
        [
            (r[2][1] - r[1][2]) / s,
            0.25 * s,
            (r[0][1] + r[1][0]) / s,
            (r[0][2] + r[2][0]) / s,
        ]
    } else if r[1][1] > r[2][2] {
        let s = (1.0 + r[1][1] - r[0][0] - r[2][2]).sqrt() * 2.0;
        [
            (r[0][2] - r[2][0]) / s,
            (r[0][1] + r[1][0]) / s,
            0.25 * s,
            (r[1][2] + r[2][1]) / s,
        ]
    } else {
        let s = (1.0 + r[2][2] - r[0][0] - r[1][1]).sqrt() * 2.0;
        [
            (r[1][0] - r[0][1]) / s,
            (r[0][2] + r[2][0]) / s,
            (r[1][2] + r[2][1]) / s,
            0.25 * s,
        ]
    };
    let norm = q.iter().map(|x| x * x).sum::<f64>().sqrt();
    let sign = if q[0] < 0.0 { -1.0 } else { 1.0 };
    q.map(|x| sign * x / norm)
}

/// Whether two affines agree to within `atol`.
pub fn close(a: &Affine, b: &Affine, atol: f64) -> bool {
    a.iter()
        .flatten()
        .zip(b.iter().flatten())
        .all(|(x, y)| (x - y).abs() <= atol)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inverse_and_product() {
        let a: Affine = [
            [0.0, -2.0, 0.0, 5.0],
            [1.5, 0.0, 0.0, -3.0],
            [0.0, 0.0, 4.0, 1.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let inverse = invert(&a).unwrap();
        assert!(close(&multiply(&a, &inverse), &IDENTITY, 1e-12));
        assert_eq!(voxel_sizes(&a), [1.5, 2.0, 4.0]);
        assert_eq!(apply(&a, [1.0, 1.0, 1.0]), [3.0, -1.5, 5.0]);
        assert!(invert(&[[0.0; 4]; 4]).is_none());
    }

    #[test]
    fn quaternion_round_trip() {
        for q in [
            [1.0, 0.0, 0.0, 0.0],
            [0.5, 0.5, 0.5, 0.5],
            [0.0, 0.0, 1.0, 0.0],
            [0.1, -0.7, 0.3, 0.64],
        ] {
            let norm = q.iter().map(|x| x * x).sum::<f64>().sqrt();
            let q = q.map(|x| x / norm);
            let back = mat_to_quat(&quat_to_mat(q));
            assert!(
                q.iter().zip(&back).all(|(a, b)| (a - b).abs() < 1e-12),
                "{q:?} {back:?}"
            );
        }
    }

    #[test]
    fn shears_are_stripped() {
        let rotation = quat_to_mat([0.5, 0.5, 0.5, 0.5]);
        let mut sheared = rotation;
        sheared[0][1] += 0.05;
        let nearest = nearest_rotation(&sheared).unwrap();
        let product = multiply3(
            &nearest,
            &std::array::from_fn(|r| std::array::from_fn(|c| nearest[c][r])),
        );
        assert!((0..3).all(|i| (product[i][i] - 1.0).abs() < 1e-12));
        assert!((determinant3(&nearest) - 1.0).abs() < 1e-12);
        let exact = nearest_rotation(&rotation).unwrap();
        assert!((0..3).all(|r| (0..3).all(|c| (exact[r][c] - rotation[r][c]).abs() < 1e-12)));
    }

    #[test]
    fn default_affine_is_centred_and_flipped() {
        let affine = shape_zoom_affine(&[3, 5], &[2.0, 3.0], true);
        assert_eq!(affine[0], [-2.0, 0.0, 0.0, 2.0]);
        assert_eq!(affine[1], [0.0, 3.0, 0.0, -6.0]);
        assert_eq!(affine[2], [0.0, 0.0, 1.0, 0.0]);
    }
}
