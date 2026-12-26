//! Fixed-width benchmark wire format. Query positions are regenerated from the transcript.
use super::{Commitment, E, FoldProof, MerkleProof, Proof, Root, RowOpening, SwitchProof};
use p3_binary_field::TowerLevel;
use p3_symmetric::MerkleCap;
use std::io::Cursor;

/// Borrow the canonical v1 bytes for the transcript and benchmark digests.
pub fn field_bytes(values: &[E]) -> &[u8] {
    const {
        assert!(cfg!(target_endian = "little") && size_of::<E>() == 16);
    }
    // SAFETY: Ghash128 is transparent over u128. All bytes are initialized,
    // and the returned slice borrows the same immutable storage.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), size_of_val(values)) }
}
/// Cursor over the message stream. Nested values share the cursor.
pub type Reader<'a> = Cursor<&'a [u8]>;
/// A decoded value or an I/O error describing malformed data.
pub type Result<T> = std::io::Result<T>;

/// Read and write a single component of the v1 benchmark format.
/// Use the free [`decode`] function to require that a complete file is consumed.
pub trait Wire: Sized {
    /// Append this value to a buffer.
    fn encode(&self, bytes: &mut Vec<u8>);
    /// Read one value and advance the cursor past it.
    fn decode(bytes: &mut Reader<'_>) -> Result<Self>;

    /// Read `count` consecutive values, with the count supplied by the caller.
    fn decode_many(bytes: &mut Reader<'_>, count: usize) -> Result<Vec<Self>> {
        (0..count).map(|_| Self::decode(bytes)).collect()
    }

    /// Read exactly `N` consecutive values into an array.
    fn decode_array<const N: usize>(bytes: &mut Reader<'_>) -> Result<[Self; N]> {
        Self::decode_many(bytes, N)?
            .try_into()
            .map_err(|_| invalid())
    }
}

pub(crate) fn invalid() -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidData, "invalid PCS encoding")
}

fn read_bytes<'a>(reader: &mut Reader<'a>, len: usize) -> Result<&'a [u8]> {
    let start = usize::try_from(reader.position()).map_err(|_| invalid())?;
    let end = start.checked_add(len).ok_or_else(invalid)?;
    let source = *reader.get_ref();
    let block = source.get(start..end).ok_or_else(invalid)?;
    reader.set_position(end as u64);
    Ok(block)
}

fn take<const N: usize>(bytes: &mut Reader<'_>) -> Result<[u8; N]> {
    Ok(read_bytes(bytes, N)?.try_into().unwrap())
}

impl Wire for u8 {
    fn encode(&self, bytes: &mut Vec<u8>) {
        bytes.push(*self);
    }
    fn decode(bytes: &mut Reader<'_>) -> Result<Self> {
        Ok(take::<1>(bytes)?[0])
    }
    fn decode_array<const N: usize>(bytes: &mut Reader<'_>) -> Result<[Self; N]> {
        take(bytes)
    }
}
impl Wire for E {
    fn encode(&self, bytes: &mut Vec<u8>) {
        bytes.extend(self.to_repr().to_le_bytes());
    }
    fn decode(bytes: &mut Reader<'_>) -> Result<Self> {
        Ok(Self::from_repr(u128::from_le_bytes(take(bytes)?)))
    }
    fn decode_many(bytes: &mut Reader<'_>, count: usize) -> Result<Vec<Self>> {
        let block = read_bytes(bytes, count.checked_mul(16).ok_or_else(invalid)?)?;
        Ok(block
            .as_chunks::<16>()
            .0
            .iter()
            .map(|&bytes| Self::from_repr(u128::from_le_bytes(bytes)))
            .collect())
    }
    fn decode_array<const N: usize>(bytes: &mut Reader<'_>) -> Result<[Self; N]> {
        let block = read_bytes(bytes, N.checked_mul(16).ok_or_else(invalid)?)?;
        Ok(core::array::from_fn(|i| {
            Self::from_repr(u128::from_le_bytes(
                block[16 * i..16 * (i + 1)].try_into().unwrap(),
            ))
        }))
    }
}
impl<T: Wire, const N: usize> Wire for [T; N] {
    fn encode(&self, bytes: &mut Vec<u8>) {
        for item in self {
            item.encode(bytes);
        }
    }
    fn decode(bytes: &mut Reader<'_>) -> Result<Self> {
        T::decode_array(bytes)
    }
}
fn encode_sequence<'a, T: Wire + 'a>(
    items: impl ExactSizeIterator<Item = &'a T>,
    bytes: &mut Vec<u8>,
) {
    bytes.extend(u32::try_from(items.len()).unwrap().to_le_bytes());
    for item in items {
        item.encode(bytes);
    }
}

fn read_length(reader: &mut Reader<'_>) -> Result<usize> {
    let count = u32::from_le_bytes(take(reader)?) as usize;
    let remaining = reader
        .get_ref()
        .len()
        .saturating_sub(reader.position() as usize);
    (count <= remaining).then_some(count).ok_or_else(invalid)
}

impl<T: Wire> Wire for Vec<T> {
    fn encode(&self, bytes: &mut Vec<u8>) {
        encode_sequence(self.iter(), bytes);
    }
    fn decode(bytes: &mut Reader<'_>) -> Result<Self> {
        let count = read_length(bytes)?;
        T::decode_many(bytes, count)
    }
}

impl Wire for Root {
    fn encode(&self, bytes: &mut Vec<u8>) {
        assert_eq!(self.roots().len(), 1);
        bytes.extend(self.roots()[0]);
    }
    fn decode(bytes: &mut Reader<'_>) -> Result<Self> {
        Ok(MerkleCap::new(vec![take(bytes)?]))
    }
}
impl Wire for MerkleProof {
    fn encode(&self, bytes: &mut Vec<u8>) {
        self.sibling_hashes.encode(bytes);
    }
    fn decode(bytes: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            sibling_hashes: Wire::decode(bytes)?,
        })
    }
}

/// Serialize one value in the same format used by the benchmark files.
pub fn encode<T: Wire>(value: &T) -> Vec<u8> {
    let mut bytes = Vec::new();
    value.encode(&mut bytes);
    bytes
}

/// Decode one complete value and reject trailing bytes. To check a proof
/// against a statement, pass the decoded value to [`crate::Pcs::verify`].
pub fn decode<T: Wire>(bytes: &[u8]) -> Result<T> {
    let mut reader = Cursor::new(bytes);
    let result = T::decode(&mut reader)?;
    if reader.position() != bytes.len() as u64 {
        return Err(invalid());
    }
    Ok(result)
}

fn write_reserved(bytes: &mut Vec<u8>) {
    bytes.extend(0u32.to_le_bytes());
}
fn read_reserved(reader: &mut Reader<'_>) -> Result<()> {
    if take::<4>(reader)? != [0; 4] {
        return Err(invalid());
    }
    Ok(())
}

macro_rules! wire_fields {
    ($type:ty, $($field:ident),+ $(,)?) => {
        impl Wire for $type {
            fn encode(&self, bytes: &mut Vec<u8>) {
                $(self.$field.encode(bytes);)+
            }
            fn decode(source: &mut Reader<'_>) -> Result<Self> {
                Ok(Self { $($field: Wire::decode(source)?,)+ })
            }
        }
    };
}
wire_fields!(Commitment, root, ood_replies);
wire_fields!(RowOpening, values, auth);
// Version 1 reserves a zero-length vector after the parent values and
// before every sumcheck. Reject nonzero markers before allocating any rows.
impl Wire for FoldProof {
    fn encode(&self, bytes: &mut Vec<u8>) {
        write_reserved(bytes);
        self.round.encode(bytes);
    }
    fn decode(source: &mut Reader<'_>) -> Result<Self> {
        read_reserved(source)?;
        Ok(Self {
            round: Wire::decode(source)?,
        })
    }
}
// V1 groups the commitments, openings (including the terminal), then sumchecks.
// Keep the public representation round-oriented without copying any payloads.
impl Wire for Proof {
    fn encode(&self, bytes: &mut Vec<u8>) {
        self.parent_values.encode(bytes);
        write_reserved(bytes);
        encode_sequence(self.switches.iter().map(|s| &s.next_commitment), bytes);
        bytes.extend(
            u32::try_from(self.switches.len() + 1)
                .unwrap()
                .to_le_bytes(),
        );
        for switch in &self.switches {
            switch.opening.encode(bytes);
        }
        self.terminal_opening.encode(bytes);
        encode_sequence(self.switches.iter().map(|s| &s.sumcheck), bytes);
        self.terminal.encode(bytes);
    }
    fn decode(source: &mut Reader<'_>) -> Result<Self> {
        let parent_values = Wire::decode(source)?;
        read_reserved(source)?;
        let commitments = Vec::<Commitment>::decode(source)?;
        let count = commitments.len();
        if read_length(source)? != count + 1 {
            return Err(invalid());
        }
        let openings = RowOpening::decode_many(source, count)?;
        let terminal_opening = RowOpening::decode(source)?;
        if read_length(source)? != count {
            return Err(invalid());
        }
        let switches = commitments
            .into_iter()
            .zip(openings)
            .map(|(next_commitment, opening)| {
                Ok(SwitchProof {
                    next_commitment,
                    opening,
                    sumcheck: FoldProof::decode(source)?,
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            parent_values,
            switches,
            terminal: Wire::decode(source)?,
            terminal_opening,
        })
    }
}
