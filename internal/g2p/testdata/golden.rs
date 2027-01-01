// Fills in the M and H lines of regex_golden.tsv: src/main.rs of a project with
// regex = "=1.12.3" and fancy-regex = "=0.13.0", run as
//     cargo run --release < old.tsv > regex_golden.tsv
// It keeps the P lines (crate, name, pattern) and T lines (text) of the input. For
// each pattern follow M lines with the first texts that match (pattern, text, and
// the ends of all groups of each match), and an H line with the FNV-1a hash of
// what the M lines of all texts would be.
use std::io::BufRead;

enum Re {
    Plain(regex::Regex),
    Fancy(fancy_regex::Regex),
}

fn unescape(s: &str) -> String {
    let mut out = String::new();
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        out.push(if c != '\\' { c } else {
            match chars.next().unwrap() { 'n' => '\n', 'r' => '\r', 't' => '\t', c => c }
        });
    }
    out
}

fn main() {
    let (mut patterns, mut texts) = (vec![], vec![]);
    for line in std::io::stdin().lock().lines().map(|l| l.unwrap()) {
        let f: Vec<&str> = line.split('\t').collect();
        match f[0] {
            "P" if f[1] == "regex" => patterns.push(Re::Plain(regex::Regex::new(&unescape(f[3])).unwrap())),
            "P" => patterns.push(Re::Fancy(fancy_regex::Regex::new(&unescape(f[3])).unwrap())),
            "T" => texts.push(unescape(f[1])),
            _ => continue,
        }
        println!("{line}");
    }
    for (p, re) in patterns.iter().enumerate() {
        let (mut hash, mut shown) = (0xcbf29ce484222325u64, 0);
        for (t, text) in texts.iter().enumerate() {
            let span = |m: Option<(usize, usize)>| m.map_or("-1,-1".to_string(), |(s, e)| format!("{s},{e}"));
            let matches: Vec<String> = match re {
                Re::Plain(re) => re.captures_iter(text)
                    .map(|c| c.iter().map(|m| span(m.map(|m| (m.start(), m.end())))).collect::<Vec<_>>().join(","))
                    .collect(),
                Re::Fancy(re) => re.captures_iter(text).map(|c| c.unwrap())
                    .map(|c| c.iter().map(|m| span(m.map(|m| (m.start(), m.end())))).collect::<Vec<_>>().join(","))
                    .collect(),
            };
            if matches.is_empty() {
                continue;
            }
            let line = format!("M\t{p}\t{t}\t{}\n", matches.join(";"));
            for b in line.bytes() {
                hash = (hash ^ b as u64).wrapping_mul(0x100000001b3);
            }
            if shown < 5 {
                print!("{line}");
                shown += 1;
            }
        }
        println!("H\t{p}\t{hash:016x}");
    }
}
