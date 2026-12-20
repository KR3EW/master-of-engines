//! Basic types shared by every crate, and the rules for the rows of a pass.
//!
//! A *row* is one token position that a pass computes. It either continues the committed state
//! of its conversation (`parent == None`) or follows another row of the same pass
//! (`parent == Some(index)`). Rows that share a parent form a tree: several candidate
//! continuations of the same prefix can be computed in one pass.

use std::fmt;

/// Token ID.
pub type TokenId = u32;
/// Position in a conversation; 0 is the first token.
pub type Position = u64;
/// Conversation ID, chosen by the caller.
pub type ConversationId = u64;

/// One row of a pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Row {
    /// The conversation the row belongs to.
    pub conversation: ConversationId,
    /// Position of the row's token in the conversation.
    pub position: Position,
    /// Index of the predecessor row in the same pass, or `None` if the row continues the
    /// committed state.
    pub parent: Option<u32>,
}

/// A violation of the row rules.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RowError {
    /// The row names a conversation the backend does not know.
    UnknownConversation {
        /// Index of the row in the pass.
        row: usize,
        /// The conversation it names.
        conversation: ConversationId,
    },
    /// `parent` does not point to an earlier row of the pass.
    ParentOutOfOrder {
        /// Index of the row in the pass.
        row: usize,
        /// Its parent index.
        parent: u32,
    },
    /// The parent row belongs to another conversation.
    ParentConversation {
        /// Index of the row in the pass.
        row: usize,
    },
    /// The position is not "committed length" (no parent) or "parent position + 1".
    Position {
        /// Index of the row in the pass.
        row: usize,
        /// The position the rules require.
        expected: Position,
        /// The position the row carries.
        found: Position,
    },
    /// A commit names a row that the last pass did not compute.
    CommitUnknownRow {
        /// The offending row index.
        row: u32,
    },
    /// The rows of a commit do not form one chain per conversation that starts at the committed
    /// state.
    CommitNotAChain {
        /// The offending row index.
        row: u32,
    },
    /// There is no pass whose rows could be committed.
    NoPendingPass,
}

impl fmt::Display for RowError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RowError::UnknownConversation { row, conversation } => {
                write!(f, "row {row}: unknown conversation {conversation}")
            }
            RowError::ParentOutOfOrder { row, parent } => {
                write!(f, "row {row}: parent {parent} is not an earlier row")
            }
            RowError::ParentConversation { row } => {
                write!(f, "row {row}: parent belongs to another conversation")
            }
            RowError::Position {
                row,
                expected,
                found,
            } => write!(f, "row {row}: position {found}, expected {expected}"),
            RowError::CommitUnknownRow { row } => {
                write!(f, "commit: row {row} is not part of the last pass")
            }
            RowError::CommitNotAChain { row } => write!(
                f,
                "commit: row {row} does not continue the committed state or the previously \
                 committed row of its conversation"
            ),
            RowError::NoPendingPass => write!(f, "commit: there is no pass to commit from"),
        }
    }
}

impl std::error::Error for RowError {}

/// Checks the rows of a pass.
///
/// `committed_len` returns the number of committed tokens of a conversation, or `None` if the
/// conversation does not exist. Rules:
///
/// 1. a parent index is smaller than the row's own index (rows are in dependency order);
/// 2. parent and child belong to the same conversation;
/// 3. a row without parent sits at the committed length of its conversation, a row with a
///    parent one position after it.
pub fn validate_rows(
    rows: &[Row],
    committed_len: impl Fn(ConversationId) -> Option<Position>,
) -> Result<(), RowError> {
    for (index, row) in rows.iter().enumerate() {
        let Some(len) = committed_len(row.conversation) else {
            return Err(RowError::UnknownConversation {
                row: index,
                conversation: row.conversation,
            });
        };
        let expected = match row.parent {
            None => len,
            Some(parent) => {
                let Some(parent_row) = rows[..index].get(parent as usize) else {
                    return Err(RowError::ParentOutOfOrder { row: index, parent });
                };
                if parent_row.conversation != row.conversation {
                    return Err(RowError::ParentConversation { row: index });
                }
                parent_row.position + 1
            }
        };
        if row.position != expected {
            return Err(RowError::Position {
                row: index,
                expected,
                found: row.position,
            });
        }
    }
    Ok(())
}

/// Checks the row list of a commit against the rows of the pass it refers to.
///
/// Per conversation the selected rows must form one chain: the first one hangs on the
/// committed state (`parent == None`), every further one names the previously selected row of
/// the same conversation as its parent. Rows of different conversations may interleave.
pub fn validate_commit(rows: &[Row], selected: &[u32]) -> Result<(), RowError> {
    // Last selected row per conversation; passes are small, a linear scan is enough.
    let mut tips: Vec<(ConversationId, u32)> = Vec::new();
    for &index in selected {
        let row = rows
            .get(index as usize)
            .ok_or(RowError::CommitUnknownRow { row: index })?;
        let tip = tips.iter_mut().find(|(c, _)| *c == row.conversation);
        match (row.parent, tip) {
            (None, None) => tips.push((row.conversation, index)),
            (Some(parent), Some(tip)) if tip.1 == parent => tip.1 = index,
            _ => return Err(RowError::CommitNotAChain { row: index }),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(conversation: u64, position: u64, parent: Option<u32>) -> Row {
        Row {
            conversation,
            position,
            parent,
        }
    }

    #[test]
    fn accepts_chain_and_tree() {
        let len = |c: u64| (c == 7).then_some(5);
        let rows = [
            row(7, 5, None),
            row(7, 6, Some(0)),
            row(7, 6, Some(0)),
            row(7, 7, Some(2)),
            row(7, 5, None),
        ];
        assert_eq!(validate_rows(&rows, len), Ok(()));
        assert_eq!(validate_commit(&rows, &[0, 2, 3]), Ok(()));
        assert_eq!(validate_commit(&rows, &[4]), Ok(()));
        assert_eq!(validate_commit(&rows, &[]), Ok(()));
    }

    #[test]
    fn rejects_broken_rows() {
        let len = |c: u64| (c < 2).then_some(3);
        assert_eq!(
            validate_rows(&[row(9, 0, None)], len),
            Err(RowError::UnknownConversation {
                row: 0,
                conversation: 9
            })
        );
        assert_eq!(
            validate_rows(&[row(0, 4, None)], len),
            Err(RowError::Position {
                row: 0,
                expected: 3,
                found: 4
            })
        );
        assert_eq!(
            validate_rows(&[row(0, 3, Some(0))], len),
            Err(RowError::ParentOutOfOrder { row: 0, parent: 0 })
        );
        assert_eq!(
            validate_rows(&[row(0, 3, None), row(1, 4, Some(0))], len),
            Err(RowError::ParentConversation { row: 1 })
        );
        assert_eq!(
            validate_rows(&[row(0, 3, None), row(0, 5, Some(0))], len),
            Err(RowError::Position {
                row: 1,
                expected: 4,
                found: 5
            })
        );
    }

    #[test]
    fn rejects_broken_commits() {
        let rows = [
            row(1, 0, None),
            row(1, 1, Some(0)),
            row(1, 1, Some(0)),
            row(2, 0, None),
        ];
        assert_eq!(
            validate_commit(&rows, &[9]),
            Err(RowError::CommitUnknownRow { row: 9 })
        );
        // A row whose parent was not committed before it.
        assert_eq!(
            validate_commit(&rows, &[1]),
            Err(RowError::CommitNotAChain { row: 1 })
        );
        // Two siblings.
        assert_eq!(
            validate_commit(&rows, &[0, 1, 2]),
            Err(RowError::CommitNotAChain { row: 2 })
        );
        // The same root twice.
        assert_eq!(
            validate_commit(&rows, &[0, 0]),
            Err(RowError::CommitNotAChain { row: 0 })
        );
        // Two conversations interleaved.
        assert_eq!(validate_commit(&rows, &[0, 3, 1]), Ok(()));
    }
}
