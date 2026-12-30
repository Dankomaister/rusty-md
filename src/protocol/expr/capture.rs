//! Value numbers for immutable operands during deletion preflight. Keep
//! subexpressions as numbers so repeated assignments such as x = x + x
//! take constant space per visit, including in the bounded loop analysis.
use super::*;
use std::collections::BTreeMap;

#[derive(PartialEq, Eq, PartialOrd, Ord)]
enum Term {
    Integer(i128),
    Real(u64),
    Not(usize),
    Binary(Binary, usize, usize),
    Call(Function, usize, Option<usize>),
}

impl From<Number> for Term {
    fn from(n: Number) -> Self {
        match n {
            Number::Int(i) => Self::Integer(i),
            Number::Real(x) => Self::Real(x.to_bits()),
        }
    }
}

#[derive(Default)]
pub(in crate::protocol) struct Captures {
    next: usize,
    terms: BTreeMap<Term, usize>,
}

impl Captures {
    pub fn fresh(&mut self) -> usize {
        let version = self.next;
        self.next += 1;
        version
    }

    fn intern(&mut self, term: Term) -> usize {
        if let Some(&key) = self.terms.get(&term) {
            return key;
        }
        let key = self.fresh();
        self.terms.insert(term, key);
        key
    }

    pub fn literal(&mut self, value: Number) -> usize {
        self.intern(value.into())
    }

    // A live read has no stable identity. Storing its result gives the
    // slot a fresh version, which subsequent pure expressions can share.
    pub fn identify(
        &mut self,
        expr: &Expr,
        known: &impl Fn(&Expr) -> Option<Number>,
        version: &impl Fn(usize) -> Option<usize>,
    ) -> Option<usize> {
        let mut child = |x: &Expr| self.identify(x, known, version);
        let term = match &*expr.node {
            Node::Literal(n) => Term::from(*n),
            Node::Slot(i) => match known(expr) {
                Some(n) => Term::from(n),
                None => return version(*i),
            },
            Node::Live(_) => Term::from(known(expr)?),
            Node::Not(x) => Term::Not(child(x)?),
            Node::Binary(op, x, y) => {
                if matches!(op, Binary::And | Binary::Or)
                    && let Some(n) = known(x).and_then(|n| op.shortcut(n))
                {
                    Term::from(n)
                } else {
                    Term::Binary(*op, child(x)?, child(y)?)
                }
            }
            Node::Call(op, x, y) if op.pure() => Term::Call(
                *op,
                child(x)?,
                match y {
                    Some(y) => Some(child(y)?),
                    None => None,
                },
            ),
            _ => return None,
        };
        Some(self.intern(term))
    }
}
