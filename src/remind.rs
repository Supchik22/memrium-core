//! Reminders in notes. A time written in an unticked checklist item ("call завтра о 9", "buy bread in 20 minutes")
//! becomes a mark with the exact date, `@2026-12-11 09:00`, which Notes shows as a small bell and which a background
//! `memrium_myelin --remind` turns into a notification when its time comes.

use std::collections::HashMap;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

/// The characters of a mark: `@2026-12-11 09:00`.
pub const MARK: usize = 17;

fn tm_of(at: i64) -> libc::tm {
    // SAFETY: localtime_r writes the whole struct it is given
    unsafe {
        let mut tm: libc::tm = std::mem::zeroed();
        let t = at as libc::time_t;
        libc::localtime_r(&t, &mut tm);
        tm
    }
}

/// The moment of a local date and time; a day or month past its end rolls over into the next.
pub fn moment(year: i32, month: i32, day: i32, hour: i32, minute: i32) -> i64 {
    // SAFETY: mktime reads and normalises the struct it is given
    unsafe {
        let mut tm: libc::tm = std::mem::zeroed();
        (tm.tm_year, tm.tm_mon, tm.tm_mday, tm.tm_hour, tm.tm_min, tm.tm_isdst) = (year - 1900, month - 1, day, hour, minute, -1);
        libc::mktime(&mut tm) as i64
    }
}

pub fn now() -> i64 {
    SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map_or(0, |d| d.as_secs() as i64)
}

pub fn mark(due: i64) -> String {
    let t = tm_of(due);
    format!("@{:04}-{:02}-{:02} {:02}:{:02}", t.tm_year + 1900, t.tm_mon + 1, t.tm_mday, t.tm_hour, t.tm_min)
}

/// The moment of a mark that `chars` starts with.
pub fn read_mark(chars: &[char]) -> Option<i64> {
    let c = chars.get(..MARK)?;
    let shape = "@0000-00-00 00:00";
    if !c.iter().zip(shape.chars()).all(|(&c, s)| if s == '0' { c.is_ascii_digit() } else { c == s }) || chars.get(MARK).is_some_and(|c| c.is_alphanumeric()) {
        return None;
    }
    let n = |a: usize, b: usize| c[a..b].iter().collect::<String>().parse::<i32>().ok();
    let (y, mo, d, h, mi) = (n(1, 5)?, n(6, 8)?, n(9, 11)?, n(12, 14)?, n(15, 17)?);
    ((1..=12).contains(&mo) && (1..=31).contains(&d) && h < 24 && mi < 60).then(|| moment(y, mo, d, h, mi))
}

const MONTHS_SHORT: [&str; 12] = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

/// How a reminder's moment is shown: "Today, 09:00", "Tomorrow, 18:30", "14 Dec, 09:00".
pub fn label(due: i64, now: i64) -> String {
    let (d, n) = (tm_of(due), tm_of(now));
    let days = (moment(d.tm_year + 1900, d.tm_mon + 1, d.tm_mday, 12, 0) - moment(n.tm_year + 1900, n.tm_mon + 1, n.tm_mday, 12, 0) + 43200).div_euclid(86400);
    let day = match days {
        -1 => "Yesterday".to_string(),
        0 => "Today".to_string(),
        1 => "Tomorrow".to_string(),
        _ if d.tm_year == n.tm_year => format!("{} {}", d.tm_mday, MONTHS_SHORT[d.tm_mon as usize % 12]),
        _ => format!("{} {} {}", d.tm_mday, MONTHS_SHORT[d.tm_mon as usize % 12], d.tm_year + 1900),
    };
    format!("{day}, {:02}:{:02}", d.tm_hour, d.tm_min)
}

struct Word {
    /// without the punctuation around it, in small letters
    text: String,
    at: Range<usize>,
}

fn words(s: &str) -> Vec<Word> {
    let mut out = Vec::new();
    let mut from = 0;
    for part in s.split_inclusive(char::is_whitespace) {
        let trimmed = part.trim_matches(|c: char| !c.is_alphanumeric());
        if !trimmed.is_empty() {
            let start = from + part.find(trimmed).unwrap_or(0);
            out.push(Word { text: trimmed.to_lowercase().replace(['’', 'ʼ'], "'"), at: start..start + trimmed.len() });
        }
        from += part.len();
    }
    out
}

fn weekday(w: &str) -> Option<i32> {
    Some(match w {
        "понеділок" | "понеділка" | "понедельник" | "monday" => 1,
        "вівторок" | "вівторка" | "вторник" | "tuesday" => 2,
        "середу" | "середа" | "среду" | "wednesday" => 3,
        "четвер" | "четверга" | "четверг" | "thursday" => 4,
        "п'ятницю" | "п'ятниця" | "пятницю" | "пятницу" | "friday" => 5,
        "суботу" | "субота" | "субботу" | "saturday" => 6,
        "неділю" | "неділя" | "воскресенье" | "sunday" => 0,
        _ => return None,
    })
}

fn month(w: &str) -> Option<i32> {
    const NAMES: [[&str; 3]; 12] = [["січня", "january", "января"], ["лютого", "february", "февраля"], ["березня", "march", "марта"], ["квітня", "april", "апреля"], ["травня", "may", "мая"], ["червня", "june", "июня"], ["липня", "july", "июля"], ["серпня", "august", "августа"], ["вересня", "september", "сентября"], ["жовтня", "october", "октября"], ["листопада", "november", "ноября"], ["грудня", "december", "декабря"]];
    NAMES.iter().position(|n| n.contains(&w)).map(|i| i as i32 + 1)
}

/// "9", "18:30", "9pm": (hour, minute, had a colon or am/pm).
fn clock(w: &str) -> Option<(i32, i32, bool)> {
    let (w, half) = match w.strip_suffix("pm").map(|r| (r, 12)).or_else(|| w.strip_suffix("am").map(|r| (r, 0))) {
        Some((r, add)) => (r, Some(add)),
        None => (w, None),
    };
    let (h, m) = w.split_once(':').unwrap_or((w, "00"));
    if h.is_empty() || h.len() > 2 || m.len() != 2 || !h.chars().chain(m.chars()).all(|c| c.is_ascii_digit()) {
        return None;
    }
    let (mut h, m): (i32, i32) = (h.parse().ok()?, m.parse().ok()?);
    if let Some(add) = half {
        h = h % 12 + add;
    }
    (h < 24 && m < 60).then_some((h, m, w.contains(':') || half.is_some()))
}

fn unit(w: &str) -> Option<i64> {
    let starts = |a: &[&str]| a.iter().any(|p| w.starts_with(p));
    Some(if starts(&["хв", "минут", "min"]) {
        60
    } else if starts(&["год", "час", "hour", "hr"]) {
        3600
    } else if starts(&["день", "дні", "днів", "дня", "дней", "day"]) {
        86400
    } else if starts(&["тиж", "недел", "week"]) {
        7 * 86400
    } else {
        return None;
    })
}

/// The line with the time written in it replaced by its mark; `None` when it names no time to come.
pub fn rewrite(line: &str, now: i64) -> Option<String> {
    let chars: Vec<char> = line.chars().collect();
    if (0..chars.len()).any(|i| read_mark(&chars[i..]).is_some()) {
        return None;
    }
    let w = words(line);
    let text = |i: usize| w.get(i).map_or("", |w| w.text.as_str());
    let n = tm_of(now);
    let (y, mo, today) = (n.tm_year + 1900, n.tm_mon + 1, n.tm_mday);

    // the words used (by number), and what they said
    let mut used: Vec<Range<usize>> = Vec::new();
    let mut day: Option<(i32, i32, i32)> = None;
    let mut by_week = false;
    let mut time: Option<(i32, i32)> = None;
    let mut part: Option<i32> = None;
    let mut after: Option<i64> = None;
    let mut i = 0;
    while i < w.len() {
        let t = text(i);
        let mut took = 1;
        if after.is_none() && matches!(t, "через" | "in") {
            let (count, at) = match text(i + 1) {
                "пів" | "півтори" => (if text(i + 1) == "пів" { 0.5 } else { 1.5 }, i + 2),
                "a" | "an" => (1.0, i + 2),
                x => x.parse::<u32>().map_or((1.0, i + 1), |c| (c as f64, i + 2)),
            };
            if let Some(u) = unit(text(at)) {
                after = Some(if u >= 86400 {
                    moment(y, mo, today + (count * (u / 86400) as f64) as i32, 9, 0)
                } else {
                    // to the next whole minute
                    (now + (count * u as f64) as i64 + 59) / 60 * 60
                });
                took = at + 1 - i;
                used.push(i..i + took);
            }
        } else if day.is_none() && matches!(t, "сьогодні" | "сегодня" | "today" | "tonight") {
            day = Some((y, mo, today));
            part = part.or((t == "tonight").then_some(19));
            used.push(i..i + 1);
        } else if day.is_none() && matches!(t, "завтра" | "tomorrow") {
            day = Some((y, mo, today + 1));
            used.push(i..i + 1);
        } else if day.is_none() && matches!(t, "післязавтра" | "послезавтра") {
            day = Some((y, mo, today + 2));
            used.push(i..i + 1);
        } else if let Some(wd) = weekday(t).filter(|_| day.is_none()) {
            day = Some((y, mo, today + (wd - n.tm_wday + 7) % 7));
            by_week = true;
            let before = i > 0 && matches!(text(i - 1), "в" | "у" | "во" | "on");
            used.push(i - usize::from(before)..i + 1);
        } else if day.is_none() && month(text(i + 1)).is_some() && t.parse::<i32>().is_ok_and(|d| (1..=31).contains(&d)) {
            let (d, m) = (t.parse().unwrap_or(1), month(text(i + 1)).unwrap_or(1));
            day = Some((if (m, d) < (mo, today) { y + 1 } else { y }, m, d));
            took = 2;
            used.push(i..i + 2);
        } else if let Some((d, m, year)) = date(t).filter(|_| day.is_none()) {
            day = Some((year.unwrap_or(if (m, d) < (mo, today) { y + 1 } else { y }), m, d));
            used.push(i..i + 1);
        } else if time.is_none() && matches!(t, "о" | "об" | "at" | "в") && clock(text(i + 1)).is_some_and(|c| c.2 || t != "в") {
            let c = clock(text(i + 1)).unwrap_or((9, 0, false));
            time = Some((c.0, c.1));
            took = if matches!(text(i + 2), "годині" | "o'clock") { 3 } else { 2 };
            used.push(i..i + took);
        } else if let Some(c) = clock(t).filter(|c| c.2 && time.is_none()) {
            time = Some((c.0, c.1));
            used.push(i..i + 1);
        } else if matches!(t, "вечора" | "ввечері" | "увечері" | "вечером") {
            part = Some(19);
            used.push(i..i + 1);
        } else if matches!(t, "ранку" | "зранку" | "вранці" | "утром") {
            part = Some(9);
            used.push(i..i + 1);
        }
        i += took;
    }

    let due = if let Some(due) = after {
        due
    } else {
        // "in the evening" alone names no day to be reminded on
        if day.is_none() && time.is_none() {
            return None;
        }
        let (mut h, m) = time.unwrap_or((part.unwrap_or(9), 0));
        if part == Some(19) && h < 12 {
            h += 12;
        }
        match day {
            Some((y, mo, d)) => {
                let due = moment(y, mo, d, h, m);
                if due <= now && by_week { moment(y, mo, d + 7, h, m) } else { due }
            }
            None => {
                let due = moment(y, mo, today, h, m);
                if due <= now { moment(y, mo, today + 1, h, m) } else { due }
            }
        }
    };
    if due <= now {
        return None;
    }

    // take the words out, and put the mark where the first of them stood
    used.sort_by_key(|r| r.start);
    let mut out = String::new();
    let mut from = 0;
    for (k, r) in used.iter().enumerate() {
        let (a, b) = (w[r.start].at.start, w[r.end - 1].at.end);
        if a < from {
            continue;
        }
        out.push_str(&line[from..a]);
        if k == 0 {
            out.push_str(&mark(due));
        }
        from = b;
        if k > 0 && (out.ends_with(' ') || out.is_empty()) {
            from += line[from..].len() - line[from..].trim_start().len();
        }
    }
    out.push_str(&line[from..]);
    Some(out.trim_end().to_string())
}

/// "12.12", "3.01.2027": (day, month, year).
fn date(w: &str) -> Option<(i32, i32, Option<i32>)> {
    let p: Vec<&str> = w.split('.').collect();
    if !(2..=3).contains(&p.len()) || p[0].len() > 2 || p[1].len() != 2 || p.get(2).is_some_and(|y| y.len() != 4) || !p.iter().all(|x| !x.is_empty() && x.chars().all(|c| c.is_ascii_digit())) {
        return None;
    }
    let (d, m): (i32, i32) = (p[0].parse().ok()?, p[1].parse().ok()?);
    ((1..=31).contains(&d) && (1..=12).contains(&m)).then(|| (d, m, p.get(2).and_then(|y| y.parse().ok())))
}

#[derive(Clone, Debug, PartialEq)]
pub struct Reminder {
    pub path: PathBuf,
    pub due: i64,
    /// the item's words, without its box and marks
    pub text: String,
}

/// The reminders of one note's text that are still to be done.
fn of_text(path: &Path, text: &str) -> Vec<Reminder> {
    let mut out = Vec::new();
    for line in text.lines() {
        let t = line.trim_start();
        if t.starts_with("- [x] ") || t.starts_with("- [X] ") {
            continue;
        }
        let chars: Vec<char> = t.chars().collect();
        let Some((i, due)) = (0..chars.len()).find_map(|i| read_mark(&chars[i..]).map(|due| (i, due))) else { continue };
        let rest: String = chars[..i].iter().chain(&chars[i + MARK..]).collect();
        let words = rest.trim_start_matches("- [ ] ").replace("**", "").split_whitespace().collect::<Vec<_>>().join(" ");
        out.push(Reminder { path: path.to_path_buf(), due, text: words });
    }
    out
}

/// What was read of each note, so that only changed ones are read again.
#[derive(Default)]
pub struct Reader(HashMap<PathBuf, (SystemTime, Vec<Reminder>)>);

impl Reader {
    pub fn all(&mut self, root: &Path) -> Vec<Reminder> {
        let mut out = Vec::new();
        for (path, at) in crate::notes::list(root) {
            let had = self.0.entry(path.clone()).or_insert((SystemTime::UNIX_EPOCH, Vec::new()));
            if had.0 != at {
                *had = (at, std::fs::read_to_string(&path).map(|t| of_text(&path, &t)).unwrap_or_default());
            }
            out.extend(had.1.iter().cloned());
        }
        out
    }
}

/// Tick the box of a reminder in its note.
pub fn tick(r: &Reminder) -> std::io::Result<()> {
    let text = std::fs::read_to_string(&r.path)?;
    let mark = mark(r.due);
    let mut done = false;
    let lines: Vec<String> = text
        .split('\n')
        .map(|l| {
            if !done && l.contains(&mark) && l.trim_start().starts_with("- [ ] ") && of_text(&r.path, l).first().is_some_and(|x| x.text == r.text) {
                done = true;
                l.replacen("- [ ] ", "- [x] ", 1)
            } else {
                l.to_string()
            }
        })
        .collect();
    std::fs::write(&r.path, lines.join("\n"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn times_in_words_become_marks() {
        // a Thursday
        let now = moment(2026, 12, 10, 15, 0);
        let is = |line: &str, want: &str| assert_eq!(rewrite(line, now).as_deref(), Some(want), "{line}");
        is("подзвонити мамі завтра о 9", "подзвонити мамі @2026-12-11 09:00");
        is("завтра о 9:30 подзвонити", "@2026-12-11 09:30 подзвонити");
        is("купити хліб через 20 хвилин", "купити хліб @2026-12-10 15:20");
        is("call Bob in an hour", "call Bob @2026-12-10 16:00");
        is("о 9 вечора кіно", "@2026-12-10 21:00 кіно");
        is("зустріч о 10", "зустріч @2026-12-11 10:00");
        is("здати звіт у п'ятницю.", "здати звіт @2026-12-11 09:00.");
        is("on thursday at 5pm gym", "@2026-12-10 17:00 gym");
        is("квитки 12.12 о 18:30", "квитки @2026-12-12 18:30");
        is("привітати 3 січня", "привітати @2027-01-03 09:00");
        is("завтра треба о 8 бігти", "@2026-12-11 08:00 треба бігти");
        for line in ["купити молоко", "версія 2.5 готова", "в 2 магазини", "сьогодні прибрати", "вже @2026-12-11 09:00 є"] {
            assert_eq!(rewrite(line, now), None, "{line}");
        }
        assert_eq!(label(moment(2026, 12, 11, 9, 0), now), "Tomorrow, 09:00");
        assert_eq!(label(moment(2027, 1, 3, 9, 0), now), "3 Jan 2027, 09:00");
    }

    #[test]
    fn unticked_items_are_reminders_and_can_be_ticked() {
        let d = std::env::temp_dir().join(format!("memrium-remind-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("a.md"), "# A\n- [ ] call @2026-12-11 09:00\n- [x] done @2026-12-11 09:00\n").unwrap();
        let all = Reader::default().all(&d);
        assert_eq!((all.len(), all[0].text.as_str(), all[0].due), (1, "call", moment(2026, 12, 11, 9, 0)));
        tick(&all[0]).unwrap();
        assert!(Reader::default().all(&d).is_empty());
        let _ = std::fs::remove_dir_all(&d);
    }
}
