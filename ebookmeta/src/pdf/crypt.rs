//! PDF standard security handler, for documents that open without a password.
//!
//! This exists only to read metadata. The primitives are not constant-time
//! and must not be reused where that matters.

use super::object::{Dict, Obj};

#[derive(Clone, Copy, PartialEq, Debug)]
enum Method {
    Identity,
    Rc4,
    Aes128,
    Aes256,
}

pub struct Crypt {
    key: Vec<u8>,
    strings: Method,
    streams: Method,
    pub encrypt_metadata: bool,
}

const PAD: [u8; 32] = [
    0x28, 0xbf, 0x4e, 0x5e, 0x4e, 0x75, 0x8a, 0x41, 0x64, 0x00, 0x4e, 0x56, 0xff, 0xfa, 0x01, 0x08,
    0x2e, 0x2e, 0x00, 0xb6, 0xd0, 0x68, 0x3e, 0x80, 0x2f, 0x0c, 0xa9, 0xfe, 0x64, 0x53, 0x69, 0x7a,
];

fn string<'a>(d: &'a Dict, key: &str) -> Option<&'a [u8]> {
    match d.get(key)? {
        Obj::Str(s) => Some(s),
        _ => None,
    }
}

impl Crypt {
    /// Derive the file key using the empty user password. None if a password
    /// is needed or the encryption scheme is not supported.
    pub fn new(d: &Dict, id: &[u8]) -> Option<Crypt> {
        if !d.get("Filter")?.is_name("Standard") {
            return None;
        }
        let v = d.int("V").unwrap_or(0);
        let r = d.int("R")?;
        let encrypt_metadata = d.get("EncryptMetadata") != Some(&Obj::Bool(false));
        let (strings, streams) = match v {
            1 | 2 => (Method::Rc4, Method::Rc4),
            4 | 5 => (filter(d, "StrF")?, filter(d, "StmF")?),
            _ => return None,
        };
        let key = match r {
            2..=4 => {
                let len = match v {
                    1 => 5,
                    2 => usize::try_from(d.int("Length").unwrap_or(40)).ok()? / 8,
                    _ => 16,
                };
                legacy_key(d, id, r, len, encrypt_metadata)?
            }
            5 | 6 => {
                let u = string(d, "U")?.get(..48)?;
                let hash = |salt: &[u8]| if r == 5 { sha256(salt) } else { hash_r6(salt) };
                if hash(&u[32..40])[..] != u[..32] {
                    return None;
                }
                let ue = string(d, "UE")?.get(..32)?;
                Aes::new(&hash(&u[40..48])).cbc_decrypt(&[0; 16], ue)
            }
            _ => return None,
        };
        // Each method requires a key of its own size.
        for m in [strings, streams] {
            if m == Method::Aes256 && key.len() != 32 || m != Method::Aes256 && m != Method::Identity && key.len() > 16 {
                return None;
            }
        }
        Some(Crypt { key, strings, streams, encrypt_metadata })
    }

    pub fn string(&self, data: &[u8], num: u32, gen: u16) -> Vec<u8> {
        self.decrypt(self.strings, data, num, gen)
    }

    pub fn stream(&self, data: &[u8], num: u32, gen: u16) -> Vec<u8> {
        self.decrypt(self.streams, data, num, gen)
    }

    /// Decrypt every string in an object that is not from an object stream.
    pub fn object(&self, o: &mut Obj, num: u32, gen: u16) {
        match o {
            Obj::Str(s) => *s = self.string(s, num, gen),
            Obj::Array(v) => v.iter_mut().for_each(|o| self.object(o, num, gen)),
            Obj::Dict(d) => d.0.iter_mut().for_each(|(_, o)| self.object(o, num, gen)),
            _ => {}
        }
    }

    fn decrypt(&self, m: Method, data: &[u8], num: u32, gen: u16) -> Vec<u8> {
        match m {
            Method::Identity => data.to_vec(),
            Method::Rc4 => rc4(&self.object_key(num, gen, b""), data),
            Method::Aes128 => aes_unwrap(&self.object_key(num, gen, b"sAlT"), data),
            Method::Aes256 => aes_unwrap(&self.key, data),
        }
    }

    fn object_key(&self, num: u32, gen: u16, salt: &[u8]) -> Vec<u8> {
        let mut k = self.key.clone();
        k.extend_from_slice(&num.to_le_bytes()[..3]);
        k.extend_from_slice(&gen.to_le_bytes());
        k.extend_from_slice(salt);
        md5(&k)[..(self.key.len() + 5).min(16)].to_vec()
    }
}

fn filter(d: &Dict, key: &str) -> Option<Method> {
    let Some(Obj::Name(name)) = d.get(key) else { return Some(Method::Identity) };
    if name == b"Identity" {
        return Some(Method::Identity);
    }
    let Obj::Dict(cf) = d.get("CF")? else { return None };
    let Obj::Dict(f) = cf.get(std::str::from_utf8(name).ok()?)? else { return None };
    match f.get("CFM") {
        Some(Obj::Name(m)) => match &m[..] {
            b"None" => Some(Method::Identity),
            b"V2" => Some(Method::Rc4),
            b"AESV2" => Some(Method::Aes128),
            b"AESV3" => Some(Method::Aes256),
            _ => None,
        },
        _ => Some(Method::Identity),
    }
}

/// Revisions 2 to 4: derive the key and check it against the U entry.
fn legacy_key(d: &Dict, id: &[u8], r: i64, len: usize, encrypt_metadata: bool) -> Option<Vec<u8>> {
    if !(5..=16).contains(&len) {
        return None;
    }
    let mut m = PAD.to_vec();
    m.extend_from_slice(string(d, "O")?.get(..32)?);
    // P is a signed 32-bit value, sometimes written as unsigned.
    m.extend_from_slice(&(d.int("P")? as u32).to_le_bytes());
    m.extend_from_slice(id);
    if r >= 4 && !encrypt_metadata {
        m.extend_from_slice(&[0xff; 4]);
    }
    let mut key = md5(&m);
    if r >= 3 {
        for _ in 0..50 {
            key = md5(&key[..len]);
        }
    }
    let key = key[..len].to_vec();
    let u = string(d, "U")?;
    let valid = if r == 2 {
        rc4(&key, &PAD) == u.get(..32)?
    } else {
        let mut m = PAD.to_vec();
        m.extend_from_slice(id);
        let mut x = md5(&m).to_vec();
        for i in 0..20u8 {
            let k: Vec<u8> = key.iter().map(|b| b ^ i).collect();
            x = rc4(&k, &x);
        }
        x == u.get(..16)?
    };
    valid.then_some(key)
}

/// ISO 32000-2 algorithm 2.B with an empty password.
fn hash_r6(salt: &[u8]) -> [u8; 32] {
    let mut k = sha256(salt).to_vec();
    let mut i = 0u32;
    loop {
        let k1 = k.repeat(64);
        let mut iv = [0; 16];
        iv.copy_from_slice(&k[16..32]);
        let e = Aes::new(&k[..16]).cbc_encrypt(&iv, &k1);
        // 256 = 1 (mod 3), so the digit sum gives the remainder.
        k = match e[..16].iter().map(|&b| b as u32).sum::<u32>() % 3 {
            0 => sha256(&e).to_vec(),
            1 => sha512_core(&e, H384)[..48].to_vec(),
            _ => sha512_core(&e, H512).to_vec(),
        };
        i += 1;
        if i >= 64 && e[e.len() - 1] as u32 <= i - 32 {
            break;
        }
    }
    let mut out = [0; 32];
    out.copy_from_slice(&k[..32]);
    out
}

/// CBC with a leading IV and PKCS#7 padding.
fn aes_unwrap(key: &[u8], data: &[u8]) -> Vec<u8> {
    if data.len() < 32 || !matches!(key.len(), 16 | 32) {
        return Vec::new();
    }
    let mut iv = [0; 16];
    iv.copy_from_slice(&data[..16]);
    let mut out = Aes::new(key).cbc_decrypt(&iv, &data[16..]);
    if let Some(&n) = out.last() {
        if (1..=16).contains(&n) {
            out.truncate(out.len() - n as usize);
        }
    }
    out
}

fn rc4(key: &[u8], data: &[u8]) -> Vec<u8> {
    let mut s: [u8; 256] = std::array::from_fn(|i| i as u8);
    let mut j = 0u8;
    for i in 0..256 {
        j = j.wrapping_add(s[i]).wrapping_add(key[i % key.len()]);
        s.swap(i, j as usize);
    }
    let (mut i, mut j) = (0u8, 0u8);
    data.iter()
        .map(|b| {
            i = i.wrapping_add(1);
            j = j.wrapping_add(s[i as usize]);
            s.swap(i as usize, j as usize);
            b ^ s[s[i as usize].wrapping_add(s[j as usize]) as usize]
        })
        .collect()
}

/// Merkle-Damgard padding to a multiple of `block` bytes.
fn pad(data: &[u8], block: usize, big_endian: bool) -> Vec<u8> {
    let len_size = block / 8;
    let mut m = data.to_vec();
    let bits = (data.len() as u64).wrapping_mul(8);
    m.push(0x80);
    while m.len() % block != block - len_size {
        m.push(0);
    }
    if big_endian {
        m.resize(m.len() + len_size - 8, 0);
        m.extend_from_slice(&bits.to_be_bytes());
    } else {
        m.extend_from_slice(&bits.to_le_bytes());
    }
    m
}

fn md5(data: &[u8]) -> [u8; 16] {
    const SHIFTS: [[u32; 4]; 4] = [[7, 12, 17, 22], [5, 9, 14, 20], [4, 11, 16, 23], [6, 10, 15, 21]];
    let k: [u32; 64] = std::array::from_fn(|i| (((i + 1) as f64).sin().abs() * 4294967296.0) as u32);
    let mut h: [u32; 4] = [0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476];
    for chunk in pad(data, 64, false).as_chunks::<64>().0 {
        let w: [u32; 16] = std::array::from_fn(|i| {
            u32::from_le_bytes(chunk.as_chunks().0[i])
        });
        let [mut a, mut b, mut c, mut d] = h;
        for i in 0..64 {
            let (f, g) = match i / 16 {
                0 => ((b & c) | (!b & d), i),
                1 => ((d & b) | (!d & c), (5 * i + 1) % 16),
                2 => (b ^ c ^ d, (3 * i + 5) % 16),
                _ => (c ^ (b | !d), (7 * i) % 16),
            };
            let x = a.wrapping_add(f).wrapping_add(k[i]).wrapping_add(w[g]);
            (a, d, c) = (d, c, b);
            b = b.wrapping_add(x.rotate_left(SHIFTS[i / 16][i % 4]));
        }
        for (x, y) in h.iter_mut().zip([a, b, c, d]) {
            *x = x.wrapping_add(y);
        }
    }
    let mut out = [0; 16];
    for (o, x) in out.as_chunks_mut().0.iter_mut().zip(h) {
        *o = x.to_le_bytes();
    }
    out
}

/// SHA-512 round constants; SHA-256 uses the upper half of the first 64.
const K: [u64; 80] = [
    0x428a2f98d728ae22, 0x7137449123ef65cd, 0xb5c0fbcfec4d3b2f, 0xe9b5dba58189dbbc,
    0x3956c25bf348b538, 0x59f111f1b605d019, 0x923f82a4af194f9b, 0xab1c5ed5da6d8118,
    0xd807aa98a3030242, 0x12835b0145706fbe, 0x243185be4ee4b28c, 0x550c7dc3d5ffb4e2,
    0x72be5d74f27b896f, 0x80deb1fe3b1696b1, 0x9bdc06a725c71235, 0xc19bf174cf692694,
    0xe49b69c19ef14ad2, 0xefbe4786384f25e3, 0x0fc19dc68b8cd5b5, 0x240ca1cc77ac9c65,
    0x2de92c6f592b0275, 0x4a7484aa6ea6e483, 0x5cb0a9dcbd41fbd4, 0x76f988da831153b5,
    0x983e5152ee66dfab, 0xa831c66d2db43210, 0xb00327c898fb213f, 0xbf597fc7beef0ee4,
    0xc6e00bf33da88fc2, 0xd5a79147930aa725, 0x06ca6351e003826f, 0x142929670a0e6e70,
    0x27b70a8546d22ffc, 0x2e1b21385c26c926, 0x4d2c6dfc5ac42aed, 0x53380d139d95b3df,
    0x650a73548baf63de, 0x766a0abb3c77b2a8, 0x81c2c92e47edaee6, 0x92722c851482353b,
    0xa2bfe8a14cf10364, 0xa81a664bbc423001, 0xc24b8b70d0f89791, 0xc76c51a30654be30,
    0xd192e819d6ef5218, 0xd69906245565a910, 0xf40e35855771202a, 0x106aa07032bbd1b8,
    0x19a4c116b8d2d0c8, 0x1e376c085141ab53, 0x2748774cdf8eeb99, 0x34b0bcb5e19b48a8,
    0x391c0cb3c5c95a63, 0x4ed8aa4ae3418acb, 0x5b9cca4f7763e373, 0x682e6ff3d6b2b8a3,
    0x748f82ee5defb2fc, 0x78a5636f43172f60, 0x84c87814a1f0ab72, 0x8cc702081a6439ec,
    0x90befffa23631e28, 0xa4506cebde82bde9, 0xbef9a3f7b2c67915, 0xc67178f2e372532b,
    0xca273eceea26619c, 0xd186b8c721c0c207, 0xeada7dd6cde0eb1e, 0xf57d4f7fee6ed178,
    0x06f067aa72176fba, 0x0a637dc5a2c898a6, 0x113f9804bef90dae, 0x1b710b35131c471b,
    0x28db77f523047d84, 0x32caab7b40c72493, 0x3c9ebe0a15c9bebc, 0x431d67c49c100d4c,
    0x4cc5d4becb3e42b6, 0x597f299cfc657e2a, 0x5fcb6fab3ad6faec, 0x6c44198c4a475817,
];

/// SHA-512 initial state; SHA-256 uses the upper halves.
const H512: [u64; 8] = [
    0x6a09e667f3bcc908, 0xbb67ae8584caa73b, 0x3c6ef372fe94f82b, 0xa54ff53a5f1d36f1,
    0x510e527fade682d1, 0x9b05688c2b3e6c1f, 0x1f83d9abfb41bd6b, 0x5be0cd19137e2179,
];

const H384: [u64; 8] = [
    0xcbbb9d5dc1059ed8, 0x629a292a367cd507, 0x9159015a3070dd17, 0x152fecd8f70e5939,
    0x67332667ffc00b31, 0x8eb44a8768581511, 0xdb0c2e0d64f98fa7, 0x47b5481dbefa4fa4,
];

fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h: [u32; 8] = std::array::from_fn(|i| (H512[i] >> 32) as u32);
    for chunk in pad(data, 64, true).as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for (x, b) in w.iter_mut().zip(chunk.as_chunks().0) {
            *x = u32::from_be_bytes(*b);
        }
        for i in 16..64 {
            let (x, y) = (w[i - 15], w[i - 2]);
            let s0 = x.rotate_right(7) ^ x.rotate_right(18) ^ (x >> 3);
            let s1 = y.rotate_right(17) ^ y.rotate_right(19) ^ (y >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let mut v = h;
        for i in 0..64 {
            let [a, b, c, _, e, f, g, hh] = v;
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add((e & f) ^ (!e & g))
                .wrapping_add((K[i] >> 32) as u32)
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let t2 = s0.wrapping_add((a & b) ^ (a & c) ^ (b & c));
            v.rotate_right(1);
            v[0] = t1.wrapping_add(t2);
            v[4] = v[4].wrapping_add(t1);
        }
        for (x, y) in h.iter_mut().zip(v) {
            *x = x.wrapping_add(y);
        }
    }
    let mut out = [0; 32];
    for (o, x) in out.as_chunks_mut().0.iter_mut().zip(h) {
        *o = x.to_be_bytes();
    }
    out
}

fn sha512_core(data: &[u8], mut h: [u64; 8]) -> [u8; 64] {
    for chunk in pad(data, 128, true).as_chunks::<128>().0 {
        let mut w = [0u64; 80];
        for (x, b) in w.iter_mut().zip(chunk.as_chunks().0) {
            *x = u64::from_be_bytes(*b);
        }
        for i in 16..80 {
            let (x, y) = (w[i - 15], w[i - 2]);
            let s0 = x.rotate_right(1) ^ x.rotate_right(8) ^ (x >> 7);
            let s1 = y.rotate_right(19) ^ y.rotate_right(61) ^ (y >> 6);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let mut v = h;
        for i in 0..80 {
            let [a, b, c, _, e, f, g, hh] = v;
            let s1 = e.rotate_right(14) ^ e.rotate_right(18) ^ e.rotate_right(41);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add((e & f) ^ (!e & g))
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(28) ^ a.rotate_right(34) ^ a.rotate_right(39);
            let t2 = s0.wrapping_add((a & b) ^ (a & c) ^ (b & c));
            v.rotate_right(1);
            v[0] = t1.wrapping_add(t2);
            v[4] = v[4].wrapping_add(t1);
        }
        for (x, y) in h.iter_mut().zip(v) {
            *x = x.wrapping_add(y);
        }
    }
    let mut out = [0; 64];
    for (o, x) in out.as_chunks_mut().0.iter_mut().zip(h) {
        *o = x.to_be_bytes();
    }
    out
}

fn gmul(mut a: u8, mut b: u8) -> u8 {
    let mut p = 0;
    while b != 0 {
        if b & 1 != 0 {
            p ^= a;
        }
        a = (a << 1) ^ if a & 0x80 != 0 { 0x1b } else { 0 };
        b >>= 1;
    }
    p
}

struct Tables {
    sbox: [u8; 256],
    inv: [u8; 256],
    /// Products with 9, 11, 13 and 14, for decryption.
    mul: [[u8; 256]; 4],
}

fn tables() -> &'static Tables {
    static T: std::sync::OnceLock<Tables> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        let mut t = Tables { sbox: [0; 256], inv: [0; 256], mul: [[0; 256]; 4] };
        for i in 0..=255u8 {
            let x = (1..=255u8).find(|&y| gmul(i, y) == 1).unwrap_or(0);
            let s = x ^ x.rotate_left(1) ^ x.rotate_left(2) ^ x.rotate_left(3) ^ x.rotate_left(4) ^ 0x63;
            t.sbox[i as usize] = s;
            t.inv[s as usize] = i;
            for (m, f) in t.mul.iter_mut().zip([9, 11, 13, 14]) {
                m[i as usize] = gmul(i, f);
            }
        }
        t
    })
}

struct Aes {
    round_keys: Vec<[u8; 16]>,
    t: &'static Tables,
}

impl Aes {
    /// `key` must be 16 or 32 bytes.
    fn new(key: &[u8]) -> Aes {
        let t = tables();
        let nk = key.len() / 4;
        let rounds = nk + 6;
        let mut w: Vec<[u8; 4]> = key.as_chunks().0.to_vec();
        let mut rcon = 1u8;
        for i in nk..4 * (rounds + 1) {
            let mut x = w[i - 1];
            if i % nk == 0 {
                x.rotate_left(1);
                x = x.map(|b| t.sbox[b as usize]);
                x[0] ^= rcon;
                rcon = gmul(rcon, 2);
            } else if nk > 6 && i % nk == 4 {
                x = x.map(|b| t.sbox[b as usize]);
            }
            w.push(std::array::from_fn(|j| x[j] ^ w[i - nk][j]));
        }
        let round_keys = w.as_chunks::<4>().0.iter().map(|c| std::array::from_fn(|i| c[i / 4][i % 4])).collect();
        Aes { round_keys, t }
    }

    fn encrypt(&self, b: [u8; 16]) -> [u8; 16] {
        let last = self.round_keys.len() - 1;
        let mut s = xor(b, self.round_keys[0]);
        for r in 1..=last {
            // SubBytes and ShiftRows
            s = std::array::from_fn(|i| self.t.sbox[s[(i + 4 * (i % 4)) % 16] as usize]);
            if r != last {
                for c in s.as_chunks_mut::<4>().0 {
                    let a = *c;
                    for i in 0..4 {
                        c[i] = gmul(a[i], 2) ^ gmul(a[(i + 1) % 4], 3) ^ a[(i + 2) % 4] ^ a[(i + 3) % 4];
                    }
                }
            }
            s = xor(s, self.round_keys[r]);
        }
        s
    }

    fn decrypt(&self, b: [u8; 16]) -> [u8; 16] {
        let last = self.round_keys.len() - 1;
        let [m9, m11, m13, m14] = &self.t.mul;
        let mut s = xor(b, self.round_keys[last]);
        for r in (0..last).rev() {
            s = std::array::from_fn(|i| self.t.inv[s[(i + 12 * (i % 4)) % 16] as usize]);
            s = xor(s, self.round_keys[r]);
            if r != 0 {
                for c in s.as_chunks_mut::<4>().0 {
                    let a = c.map(usize::from);
                    for i in 0..4 {
                        c[i] = m14[a[i]] ^ m11[a[(i + 1) % 4]] ^ m13[a[(i + 2) % 4]] ^ m9[a[(i + 3) % 4]];
                    }
                }
            }
        }
        s
    }

    /// Whole blocks only; a trailing partial block is dropped.
    fn cbc_decrypt(&self, iv: &[u8; 16], data: &[u8]) -> Vec<u8> {
        let mut prev = *iv;
        let mut out = Vec::with_capacity(data.len());
        for &c in data.as_chunks().0 {
            out.extend_from_slice(&xor(self.decrypt(c), prev));
            prev = c;
        }
        out
    }

    fn cbc_encrypt(&self, iv: &[u8; 16], data: &[u8]) -> Vec<u8> {
        let mut prev = *iv;
        let mut out = Vec::with_capacity(data.len());
        for &c in data.as_chunks().0 {
            prev = self.encrypt(xor(c, prev));
            out.extend_from_slice(&prev);
        }
        out
    }
}

fn xor(a: [u8; 16], b: [u8; 16]) -> [u8; 16] {
    std::array::from_fn(|i| a[i] ^ b[i])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(b: &[u8]) -> String {
        b.iter().map(|c| format!("{c:02x}")).collect()
    }

    #[test]
    fn hashes() {
        let long = [b'a'; 200];
        assert_eq!(hex(&md5(b"abc")), "900150983cd24fb0d6963f7d28e17f72");
        assert_eq!(hex(&md5(&long)), "887f30b43b2867f4a9accceee7d16e6c");
        assert_eq!(hex(&sha256(b"abc")), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        assert_eq!(hex(&sha256(&long)), "c2a908d98f5df987ade41b5fce213067efbcc21ef2240212a41e54b5e7c28ae5");
        assert_eq!(hex(&sha512_core(b"abc", H384)[..48]), "cb00753f45a35e8bb5a03d699ac65007272c32ab0eded1631a8b605a43ff5bed8086072ba1e7cc2358baeca134c825a7");
        assert_eq!(hex(&sha512_core(&long, H384)[..48]), "0691b6e978614b67d60557b2a2cddd53406508522efa21c624dbbfa8ab6e726d5c586b489c7c09f24109a64c10211d48");
        assert_eq!(hex(&sha512_core(b"abc", H512)), "ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f");
        assert_eq!(hex(&sha512_core(&long, H512)), "4b11459c33f52a22ee8236782714c150a3b2c60994e9acee17fe68947a3e6789f31e7668394592da7bef827cddca88c4e6f86e4df7ed1ae6cba71f3e98faee9f");
    }

    #[test]
    fn rc4_vector() {
        assert_eq!(hex(&rc4(b"Key", b"Plaintext")), "bbf316e8d940af0ad3");
    }

    /// FIPS 197, appendix C.
    #[test]
    fn aes_vectors() {
        let plain: [u8; 16] = std::array::from_fn(|i| (i * 17) as u8);
        for (n, cipher) in [
            (16u8, "69c4e0d86a7b0430d8cdb78070b4c55a"),
            (32, "8ea2b7ca516745bfeafc49904b496089"),
        ] {
            let aes = Aes::new(&(0..n).collect::<Vec<u8>>());
            let c = aes.encrypt(plain);
            assert_eq!(hex(&c), cipher);
            assert_eq!(aes.decrypt(c), plain);
        }
    }

    #[test]
    fn cbc_round_trip() {
        let aes = Aes::new(&[7; 16]);
        let data = [9u8; 64];
        assert_eq!(aes.cbc_decrypt(&[3; 16], &aes.cbc_encrypt(&[3; 16], &data)), data);
        assert!(aes_unwrap(&[0; 16], &[0; 20]).is_empty());
    }
}
