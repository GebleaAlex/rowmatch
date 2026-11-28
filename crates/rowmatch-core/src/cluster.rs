//! Grouping rows connected by matches.
//!
//! The simplest rule is transitive: if A matches B and B matches C, all three are one entity
//! ([`connected_components`]). It has a weakness. One wrong match between two groups of ten
//! rows merges twenty rows, and a few such matches chain whole groups together.
//! [`cohesive_clusters`] asks for more before joining two groups: enough of the pairs between
//! them have to be matches, not just one.

use rustc_hash::FxHashMap;

/// Disjoint sets with path halving and union by size: effectively constant time per operation.
#[derive(Debug, Clone)]
pub struct UnionFind {
    parent: Vec<u32>,
    size: Vec<u32>,
}

impl UnionFind {
    pub fn new(n: usize) -> Self {
        Self {
            parent: (0..n as u32).collect(),
            size: vec![1; n],
        }
    }

    pub fn find(&mut self, mut x: u32) -> u32 {
        while self.parent[x as usize] != x {
            let grandparent = self.parent[self.parent[x as usize] as usize];
            self.parent[x as usize] = grandparent;
            x = grandparent;
        }
        x
    }

    /// Joins the sets of `a` and `b`. Returns false if they were already together.
    pub fn union(&mut self, a: u32, b: u32) -> bool {
        let (mut ra, mut rb) = (self.find(a), self.find(b));
        if ra == rb {
            return false;
        }
        if self.size[ra as usize] < self.size[rb as usize] {
            std::mem::swap(&mut ra, &mut rb);
        }
        self.parent[rb as usize] = ra;
        self.size[ra as usize] += self.size[rb as usize];
        true
    }
}

/// A cluster id for each of `n` rows, given the pairs that matched.
///
/// Matching is treated as transitive: if A matches B and B matches C, all three share a cluster.
/// The id of a cluster is the lowest row index in it, so ids do not depend on the order of the
/// pairs and a row that matched nothing is its own cluster.
pub fn connected_components(n: usize, pairs: impl IntoIterator<Item = (u32, u32)>) -> Vec<u32> {
    let mut sets = UnionFind::new(n);
    for (a, b) in pairs {
        sets.union(a, b);
    }
    let mut lowest: Vec<u32> = (0..n as u32).collect();
    for row in 0..n as u32 {
        let root = sets.find(row) as usize;
        lowest[root] = lowest[root].min(row);
    }
    (0..n as u32)
        .map(|row| lowest[sets.find(row) as usize])
        .collect()
}

/// A cluster id for each of `n` rows, joining two groups only when they hold together.
///
/// `links` are the matched pairs with their probability. They are taken strongest first. A link
/// joins the groups of its two rows only if the links between the groups are at least
/// `cohesion` of all the pairs between them; otherwise it is left unfollowed and the groups
/// stay apart. Two single rows always join, since their one pair is a link. With `cohesion` 0
/// this is [`connected_components`].
///
/// With `cohesion` 0.3, a row joins a group of ten when it matches at least three of them, and
/// two groups of ten join when thirty of the hundred pairs between them match. A chain A-B-C,
/// where A and C do not match each other, still forms one cluster: one pair of two is enough.
///
/// As in [`connected_components`], the id of a cluster is its lowest row index. The result does
/// not depend on the order of `links`. It can depend on the order of the rows: links of equal
/// strength are followed in row order, and although a last pass moves a row to the group that
/// holds most of its links, two tables with the same rows in another order may be clustered a
/// little differently where groups are loosely linked.
pub fn cohesive_clusters(n: usize, links: &[(u32, u32, f64)], cohesion: f64) -> Vec<u32> {
    if cohesion <= 0.0 {
        return connected_components(n, links.iter().map(|&(a, b, _)| (a, b)));
    }
    let mut order: Vec<(u32, u32, f64)> = links
        .iter()
        .map(|&(a, b, p)| (a.min(b), a.max(b), p))
        .collect();
    // A pair listed twice counts once, with its higher probability.
    order.sort_unstable_by(|x, y| x.0.cmp(&y.0).then(x.1.cmp(&y.1)).then(y.2.total_cmp(&x.2)));
    order.dedup_by_key(|link| (link.0, link.1));
    order.sort_unstable_by(|x, y| y.2.total_cmp(&x.2).then(x.0.cmp(&y.0)).then(x.1.cmp(&y.1)));

    // Who each row is linked to, as one flat list with the start of every row's part.
    let mut start = vec![0usize; n + 1];
    for &(a, b, _) in &order {
        start[a as usize + 1] += 1;
        start[b as usize + 1] += 1;
    }
    for row in 0..n {
        start[row + 1] += start[row];
    }
    let mut linked = vec![0u32; start[n]];
    let mut next = start.clone();
    for &(a, b, _) in &order {
        linked[next[a as usize]] = b;
        next[a as usize] += 1;
        linked[next[b as usize]] = a;
        next[b as usize] += 1;
    }

    // The group of each row, and the rows of every group that has more than one.
    let mut group: Vec<u32> = (0..n as u32).collect();
    let mut members: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
    // Pairs of groups that were too loosely linked, with the sizes they had then: nothing has
    // changed until one of them grows, so the count need not be repeated for every link.
    let mut refused: FxHashMap<(u32, u32), (usize, usize)> = FxHashMap::default();

    for &(a, b, _) in &order {
        let (mut small, mut large) = (group[a as usize], group[b as usize]);
        if small == large {
            continue;
        }
        let size = |g: u32| members.get(&g).map_or(1, Vec::len);
        if size(small) > size(large) {
            std::mem::swap(&mut small, &mut large);
        }
        let (small_size, large_size) = (size(small), size(large));
        if small_size * large_size > 1 {
            let key = (small.min(large), small.max(large));
            if refused.get(&key) == Some(&(small_size, large_size)) {
                continue;
            }
            let single = [small];
            let rows = members.get(&small).map_or(&single[..], Vec::as_slice);
            let between: usize = rows
                .iter()
                .map(|&row| {
                    linked[start[row as usize]..start[row as usize + 1]]
                        .iter()
                        .filter(|&&other| group[other as usize] == large)
                        .count()
                })
                .sum();
            if (between as f64) < cohesion * (small_size * large_size) as f64 {
                refused.insert(key, (small_size, large_size));
                continue;
            }
        }
        let moved = members.remove(&small).unwrap_or_else(|| vec![small]);
        for &row in &moved {
            group[row as usize] = large;
        }
        members
            .entry(large)
            .or_insert_with(|| vec![large])
            .extend(moved);
    }

    // Links of equal strength are followed in row order, so a row can be picked up by the one
    // link it has to another group before its own group has formed. One pass puts such a row
    // back where most of its links are.
    let mut tally: FxHashMap<u32, usize> = FxHashMap::default();
    for row in 0..n {
        let neighbours = &linked[start[row]..start[row + 1]];
        if neighbours.len() < 2 {
            continue;
        }
        tally.clear();
        for &other in neighbours {
            *tally.entry(group[other as usize]).or_default() += 1;
        }
        let own = group[row];
        let at_home = tally.get(&own).copied().unwrap_or(0);
        let best = tally
            .iter()
            .map(|(&g, &links)| (links, std::cmp::Reverse(g)))
            .max()
            .map(|(links, g)| (links, g.0));
        if let Some((links, target)) = best
            && target != own
            && links > at_home
        {
            group[row] = target;
        }
    }

    // A group may have lost the row it was named after, so ids are worked out afresh.
    let mut lowest: FxHashMap<u32, u32> = FxHashMap::default();
    for row in 0..n as u32 {
        lowest.entry(group[row as usize]).or_insert(row);
    }
    (0..n).map(|row| lowest[&group[row]]).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    /// Two groups of four rows, each fully linked, and `bridges` links between them.
    fn two_groups(bridges: &[(u32, u32)]) -> Vec<(u32, u32, f64)> {
        let mut links = Vec::new();
        for base in [0u32, 4] {
            for a in base..base + 4 {
                for b in a + 1..base + 4 {
                    links.push((a, b, 0.99));
                }
            }
        }
        links.extend(bridges.iter().map(|&(a, b)| (a, b, 0.95)));
        links
    }

    #[test]
    fn one_link_does_not_join_two_groups() {
        let links = two_groups(&[(3, 4)]);
        assert_eq!(
            connected_components(8, links.iter().map(|l| (l.0, l.1))),
            [0; 8]
        );
        assert_eq!(cohesive_clusters(8, &links, 0.3), [0, 0, 0, 0, 4, 4, 4, 4]);
    }

    #[test]
    fn enough_links_join_two_groups() {
        // Five of the sixteen pairs between the groups: more than three in ten.
        let links = two_groups(&[(0, 4), (1, 5), (2, 6), (3, 7), (0, 5)]);
        assert_eq!(cohesive_clusters(8, &links, 0.3), [0; 8]);
        // Four of sixteen is not.
        let links = two_groups(&[(0, 4), (1, 5), (2, 6), (3, 7)]);
        assert_eq!(cohesive_clusters(8, &links, 0.3), [0, 0, 0, 0, 4, 4, 4, 4]);
    }

    #[test]
    fn a_short_chain_is_still_one_cluster() {
        let links = [(0, 1, 0.99), (1, 2, 0.95), (2, 3, 0.93)];
        assert_eq!(cohesive_clusters(5, &links, 0.3), [0, 0, 0, 0, 4]);
        // A row that matches one member of a larger group stays out.
        let mut links = two_groups(&[]);
        links.truncate(6);
        links.push((3, 4, 0.9));
        assert_eq!(cohesive_clusters(5, &links, 0.3), [0, 0, 0, 0, 4]);
    }

    /// Two groups of three, fully linked, and one link between them, all equally strong. In
    /// row order the bridge 2-3 is followed before row 3 has met its own group, whatever the
    /// rows are called.
    #[test]
    fn a_row_ends_up_with_the_group_it_is_most_linked_to() {
        let graph = |a: [u32; 3], b: [u32; 3]| {
            let mut links = Vec::new();
            for group in [a, b] {
                links.push((group[0], group[1], 0.97));
                links.push((group[0], group[2], 0.97));
                links.push((group[1], group[2], 0.97));
            }
            links.push((a[2], b[0], 0.97));
            links
        };
        assert_eq!(
            cohesive_clusters(6, &graph([0, 1, 2], [3, 4, 5]), 0.3),
            [0, 0, 0, 3, 3, 3]
        );
        assert_eq!(
            cohesive_clusters(6, &graph([0, 2, 4], [1, 3, 5]), 0.3),
            [0, 1, 0, 1, 0, 1]
        );
    }

    #[test]
    fn a_pair_listed_twice_counts_once() {
        let once = [(0, 1, 0.99), (2, 3, 0.99), (0, 2, 0.95), (4, 5, 0.945)];
        let mut twice = once.to_vec();
        twice.push((2, 0, 0.94));
        assert_eq!(
            cohesive_clusters(6, &twice, 0.5),
            cohesive_clusters(6, &once, 0.5)
        );
    }

    #[test]
    fn stronger_links_are_followed_first() {
        // Row 2 matches row 0 of the pair {0, 1} and row 3 of the pair {3, 4}. It can join
        // either, but not bring them together: the stronger link decides.
        let links = |to_first: f64, to_second: f64| {
            [
                (0, 1, 0.99),
                (3, 4, 0.99),
                (2, 0, to_first),
                (2, 3, to_second),
            ]
        };
        assert_eq!(
            cohesive_clusters(5, &links(0.97, 0.95), 0.3),
            [0, 0, 0, 3, 3]
        );
        assert_eq!(
            cohesive_clusters(5, &links(0.93, 0.95), 0.3),
            [0, 0, 2, 2, 2]
        );
        assert_eq!(cohesive_clusters(5, &links(0.93, 0.95), 0.0), [0; 5]);
    }

    proptest! {
        #[test]
        fn ids_do_not_depend_on_pair_order(
            pairs in proptest::collection::vec((0u32..30, 0u32..30), 0..60),
        ) {
            let forward = connected_components(30, pairs.iter().copied());
            let backward = connected_components(30, pairs.iter().rev().map(|&(a, b)| (b, a)));
            prop_assert_eq!(&forward, &backward);
            for (row, &id) in forward.iter().enumerate() {
                prop_assert!(id as usize <= row);
                prop_assert_eq!(forward[id as usize], id);
            }
            for &(a, b) in &pairs {
                prop_assert_eq!(forward[a as usize], forward[b as usize]);
            }
        }

        #[test]
        fn cohesive_clusters_are_parts_of_components_and_ignore_link_order(
            pairs in proptest::collection::vec((0u32..30, 0u32..30, 0u32..4), 0..80),
            cohesion in 0.0f64..1.0,
        ) {
            let links: Vec<(u32, u32, f64)> = pairs
                .iter()
                .filter(|(a, b, _)| a != b)
                .map(|&(a, b, p)| (a, b, 0.9 + f64::from(p) / 50.0))
                .collect();
            // The same pair listed twice keeps its first probability, so drop repeats here.
            let mut seen = std::collections::HashSet::new();
            let links: Vec<(u32, u32, f64)> = links
                .into_iter()
                .filter(|&(a, b, _)| seen.insert((a.min(b), a.max(b))))
                .collect();
            let components = connected_components(30, links.iter().map(|l| (l.0, l.1)));
            let clusters = cohesive_clusters(30, &links, cohesion);
            let reversed: Vec<(u32, u32, f64)> =
                links.iter().rev().map(|&(a, b, p)| (b, a, p)).collect();
            prop_assert_eq!(&clusters, &cohesive_clusters(30, &reversed, cohesion));
            for (row, &id) in clusters.iter().enumerate() {
                prop_assert!(id as usize <= row);
                prop_assert_eq!(clusters[id as usize], id);
                // Rows of one cluster are always in one component.
                prop_assert_eq!(components[row], components[id as usize]);
            }
            prop_assert_eq!(cohesive_clusters(30, &links, 0.0), components);
        }
    }
}
