//! The model's text -> the SVG file.
//!
//! - `extract`: Baidu's rule (the first `<svg ...>...</svg>`, and it must parse as XML).
//! - `crop_to_image`: the model always writes `width="1024" height="1024" viewBox="0 0 1024 1024"`
//!   over the whole padded 2048 square, at half scale, and leaves the grey bars empty
//!   (docs/LEARNINGS.md). Setting the viewBox to the image's own area and width/height to the
//!   image's size is exact: no path is touched.
//! - `safety`: an SVG is a document that can carry code. The window never inserts the model's
//!   markup as is (D10); the report names anything active or external.

use std::collections::HashSet;

use anyhow::{Result, bail};

/// Baidu's extraction: the first `<svg ...>...</svg>` that parses as XML.
pub fn extract(raw: &str) -> Result<String> {
    let Some(start) = find_svg_start(raw) else { bail!("incomplete SVG: no <svg> element") };
    let Some(end_rel) = raw[start..].find("</svg>") else { bail!("incomplete SVG: no </svg>") };
    let svg = &raw[start..start + end_rel + "</svg>".len()];
    if let Err(e) = roxmltree::Document::parse_with_options(svg, parse_options()) {
        bail!("invalid XML: {e}");
    }
    Ok(svg.to_string())
}

fn parse_options<'a>() -> roxmltree::ParsingOptions<'a> {
    roxmltree::ParsingOptions { allow_dtd: false, ..Default::default() }
}

fn find_svg_start(raw: &str) -> Option<usize> {
    let mut from = 0;
    while let Some(i) = raw[from..].find("<svg") {
        let at = from + i;
        let next = raw[at + 4..].chars().next();
        if matches!(next, Some(c) if c.is_whitespace() || c == '>' || c == '/') {
            return Some(at);
        }
        from = at + 4;
    }
    None
}

fn find_tag_end(s: &str, lt: usize) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut i = lt + 1;
    let mut quote: u8 = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if quote != 0 {
            if b == quote {
                quote = 0;
            }
        } else if b == b'"' || b == b'\'' {
            quote = b;
        } else if b == b'>' {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// Tag name at the start of an opening tag's interior (e.g. `path d="..."` -> `path`).
fn tag_name(inner: &str) -> Option<&str> {
    let bytes = inner.as_bytes();
    let first = *bytes.first()?;
    if !(first.is_ascii_alphabetic() || first == b'_') {
        return None;
    }
    let len = bytes
        .iter()
        .take_while(|&&b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.' | b':'))
        .count();
    Some(&inner[..len])
}

/// Byte span of the `id` attribute's value inside a start tag's interior (between `<` and `>`).
fn find_id_value_span(inner: &str) -> Option<(usize, usize)> {
    let name = tag_name(inner)?;
    let bytes = inner.as_bytes();
    let mut i = name.len();
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() || bytes[i] == b'/' {
            break;
        }
        let attr_start = i;
        while i < bytes.len() && !bytes[i].is_ascii_whitespace() && bytes[i] != b'=' && bytes[i] != b'/' {
            i += 1;
        }
        let attr_name = &inner[attr_start..i];
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() || bytes[i] != b'=' {
            continue;
        }
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() || (bytes[i] != b'"' && bytes[i] != b'\'') {
            continue;
        }
        let q = bytes[i];
        i += 1;
        let val_start = i;
        while i < bytes.len() && bytes[i] != q {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let val_end = i;
        i += 1;
        if attr_name == "id" {
            return Some((val_start, val_end));
        }
    }
    None
}

/// Resolve duplicate XML `id` attributes outside `<defs>` (learned from `fish2lab/unlimited-svg-mlx`).
///
/// Unlimited-SVG frequently emits e.g. `<linearGradient id="body">` inside `<defs>` and
/// `<g id="body">` in the SVG body. Strict SVG renderers (Figma, Illustrator, `resvg`) fail
/// `url(#body)` lookups on duplicate IDs and paint those shapes black. Keeping `<defs>` IDs
/// intact and renaming only colliding body IDs to `layer-<id>` fixes strict renderers while
/// leaving non-colliding SVGs byte-identical.
pub fn sanitize_duplicate_ids(svg: &str) -> String {
    let mut defs_ids: HashSet<String> = HashSet::new();
    let mut all_ids: HashSet<String> = HashSet::new();
    let mut defs_depth: usize = 0;
    let mut pos = 0;
    while let Some(rel) = svg[pos..].find('<') {
        let lt = pos + rel;
        if svg[lt..].starts_with("<!--") {
            let Some(end) = svg[lt + 4..].find("-->") else { break };
            pos = lt + 4 + end + 3;
            continue;
        }
        if svg[lt..].starts_with("<![CDATA[") {
            let Some(end) = svg[lt + 9..].find("]]>") else { break };
            pos = lt + 9 + end + 3;
            continue;
        }
        let Some(gt) = find_tag_end(svg, lt) else { break };
        let inner = &svg[lt + 1..gt];
        pos = gt + 1;
        if inner.starts_with('?') || inner.starts_with('!') {
            continue;
        }
        if let Some(rest) = inner.strip_prefix('/') {
            if rest.trim() == "defs" {
                defs_depth = defs_depth.saturating_sub(1);
            }
            continue;
        }
        let self_closing = inner.trim_end().ends_with('/');
        let Some(name) = tag_name(inner) else { continue };
        let in_defs = defs_depth > 0 || name == "defs";
        if let Some((vs, ve)) = find_id_value_span(inner) {
            let val = &inner[vs..ve];
            all_ids.insert(val.to_string());
            if in_defs {
                defs_ids.insert(val.to_string());
            }
        }
        if name == "defs" && !self_closing {
            defs_depth += 1;
        }
    }

    let mut used = defs_ids.clone();
    let mut replacements: Vec<(usize, usize, String)> = Vec::new();
    defs_depth = 0;
    pos = 0;
    while let Some(rel) = svg[pos..].find('<') {
        let lt = pos + rel;
        if svg[lt..].starts_with("<!--") {
            let Some(end) = svg[lt + 4..].find("-->") else { break };
            pos = lt + 4 + end + 3;
            continue;
        }
        if svg[lt..].starts_with("<![CDATA[") {
            let Some(end) = svg[lt + 9..].find("]]>") else { break };
            pos = lt + 9 + end + 3;
            continue;
        }
        let Some(gt) = find_tag_end(svg, lt) else { break };
        let inner = &svg[lt + 1..gt];
        pos = gt + 1;
        if inner.starts_with('?') || inner.starts_with('!') {
            continue;
        }
        if let Some(rest) = inner.strip_prefix('/') {
            if rest.trim() == "defs" {
                defs_depth = defs_depth.saturating_sub(1);
            }
            continue;
        }
        let self_closing = inner.trim_end().ends_with('/');
        let Some(name) = tag_name(inner) else { continue };
        let in_defs = defs_depth > 0 || name == "defs";
        if !in_defs
            && let Some((vs, ve)) = find_id_value_span(inner)
        {
            let val = &inner[vs..ve];
            if used.contains(val) {
                let mut cand = format!("layer-{val}");
                let mut n = 2usize;
                while all_ids.contains(&cand) || used.contains(&cand) {
                    cand = format!("layer-{val}-{n}");
                    n += 1;
                }
                used.insert(cand.clone());
                replacements.push((lt + 1 + vs, lt + 1 + ve, cand));
            } else {
                used.insert(val.to_string());
            }
        }
        if name == "defs" && !self_closing {
            defs_depth += 1;
        }
    }

    if replacements.is_empty() {
        return svg.to_string();
    }
    let mut out = String::with_capacity(svg.len() + replacements.len() * 8);
    let mut cursor = 0;
    for (s, e, rep) in replacements {
        out.push_str(&svg[cursor..s]);
        out.push_str(&rep);
        cursor = e;
    }
    out.push_str(&svg[cursor..]);
    out
}

/// Close a cut-off SVG (stopped by the token cap, loop guard, or Cancel) at the last complete tag
/// and verify that it parses as XML with at least one child element. Never overwrites `<name>.svg`:
/// callers write this as a clearly marked `<name>.partial.svg` copy.
pub fn repair_partial(raw: &str) -> Result<String> {
    let Some(start) = find_svg_start(raw) else { bail!("no <svg> element to repair") };
    let slice = &raw[start..];
    let mut open_stack: Vec<String> = Vec::new();
    let mut pos = 0;
    let mut last_good = 0;
    let mut saw_root = false;

    while let Some(rel) = slice[pos..].find('<') {
        let lt = pos + rel;
        if slice[lt..].starts_with("<!--") {
            let Some(end) = slice[lt + 4..].find("-->") else { break };
            pos = lt + 4 + end + 3;
            last_good = pos;
            continue;
        }
        if slice[lt..].starts_with("<![CDATA[") {
            let Some(end) = slice[lt + 9..].find("]]>") else { break };
            pos = lt + 9 + end + 3;
            last_good = pos;
            continue;
        }
        let Some(gt) = find_tag_end(slice, lt) else { break };
        let inner = &slice[lt + 1..gt];
        if inner.starts_with('?') || inner.starts_with('!') {
            pos = gt + 1;
            last_good = pos;
            continue;
        }
        if let Some(rest) = inner.strip_prefix('/') {
            let close_name = rest.trim();
            if open_stack.last().map(String::as_str) != Some(close_name) {
                break;
            }
            open_stack.pop();
            pos = gt + 1;
            last_good = pos;
            if saw_root && open_stack.is_empty() {
                break;
            }
            continue;
        }
        let self_closing = inner.trim_end().ends_with('/');
        let Some(name) = tag_name(inner) else { break };
        if !saw_root {
            if name != "svg" {
                break;
            }
            saw_root = true;
        }
        if !self_closing {
            open_stack.push(name.to_string());
        }
        pos = gt + 1;
        last_good = pos;
    }

    if !saw_root || last_good == 0 {
        bail!("no complete <svg> start tag to repair");
    }
    let mut repaired = slice[..last_good].trim_end().to_string();
    for tag in open_stack.iter().rev() {
        repaired.push_str(&format!("</{tag}>"));
    }
    if let Err(e) = roxmltree::Document::parse_with_options(&repaired, parse_options()) {
        bail!("repaired SVG is not valid XML: {e}");
    }
    if stats(&repaired).0 <= 1 {
        bail!("partial SVG has no drawn elements yet");
    }
    Ok(repaired)
}

fn fmt_num(v: f64) -> String {
    let s = format!("{v:.3}");
    let s = s.trim_end_matches('0').trim_end_matches('.');
    if s.is_empty() || s == "-0" { "0".into() } else { s.to_string() }
}

/// Replace one attribute's value in the root `<svg ...>` tag (or add it).
fn set_root_attr(svg: &str, name: &str, value: &str) -> String {
    let tag_end = svg.find('>').unwrap_or(svg.len());
    let (head, tail) = svg.split_at(tag_end);
    let needle = format!(" {name}=\"");
    if let Some(i) = head.find(&needle) {
        let vstart = i + needle.len();
        if let Some(vlen) = head[vstart..].find('"') {
            return format!("{}{}{}{}", &head[..vstart], value, &head[vstart + vlen..], tail);
        }
    }
    let insert_at = if head.ends_with('/') { head.len() - 1 } else { head.len() };
    format!("{} {name}=\"{value}\"{}{}", &head[..insert_at], &head[insert_at..], tail)
}

/// The viewBox of the model's canvas (`0 0 1024 1024` in every output seen so far).
fn root_viewbox(svg: &str) -> Option<[f64; 4]> {
    let doc = roxmltree::Document::parse_with_options(svg, parse_options()).ok()?;
    let vb = doc.root_element().attribute("viewBox")?;
    let v: Vec<f64> = vb.split(|c: char| c.is_whitespace() || c == ',').filter(|s| !s.is_empty()).filter_map(|s| s.parse().ok()).collect();
    (v.len() == 4).then(|| [v[0], v[1], v[2], v[3]])
}

/// Crop the canvas to the image's own area. `placed` is the image's box inside the 2048 square
/// (`prepare::Prepared::placed`); `source` its size, used for width/height.
pub fn crop_to_image(svg: &str, placed: (u32, u32, u32, u32), source: (u32, u32), square: u32) -> String {
    let Some([vx, vy, vw, vh]) = root_viewbox(svg) else { return svg.to_string() };
    let (sx, sy) = (vw / square as f64, vh / square as f64);
    let (x, y, w, h) = placed;
    let vb = format!(
        "{} {} {} {}",
        fmt_num(vx + x as f64 * sx),
        fmt_num(vy + y as f64 * sy),
        fmt_num(w as f64 * sx),
        fmt_num(h as f64 * sy)
    );
    let out = set_root_attr(svg, "viewBox", &vb);
    let out = set_root_attr(&out, "width", &source.0.to_string());
    set_root_attr(&out, "height", &source.1.to_string())
}

/// First font family name from a CSS fallback stack (e.g. `"'Arial', 'Helvetica', sans-serif"` -> `"Arial"`).
fn single_font_family(value: &str) -> String {
    value
        .split(',')
        .next()
        .unwrap_or(value)
        .trim()
        .trim_matches(|c| c == '\'' || c == '"')
        .trim()
        .to_string()
}

/// Extract an attribute's value from a tag's interior (between `<` and `>`).
fn get_attr_value<'a>(inner: &'a str, target: &str) -> Option<(usize, usize, usize, usize, &'a str)> {
    let name = tag_name(inner)?;
    let bytes = inner.as_bytes();
    let mut i = name.len();
    while i < bytes.len() {
        let ws_start = i;
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() || bytes[i] == b'/' {
            break;
        }
        let attr_start = i;
        while i < bytes.len() && !bytes[i].is_ascii_whitespace() && bytes[i] != b'=' && bytes[i] != b'/' {
            i += 1;
        }
        let attr_name = &inner[attr_start..i];
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() || bytes[i] != b'=' {
            continue;
        }
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() || (bytes[i] != b'"' && bytes[i] != b'\'') {
            continue;
        }
        let q = bytes[i];
        i += 1;
        let val_start = i;
        while i < bytes.len() && bytes[i] != q {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let val_end = i;
        i += 1;
        if attr_name == target {
            return Some((ws_start, i, val_start, val_end, &inner[val_start..val_end]));
        }
    }
    None
}

/// Make an Unlimited-SVG file open reliably in Adobe Illustrator (learned from
/// `biaoto/ComfyUI-AdobeSVG`):
/// 1. Deduplicate body `id`s that collide with `<defs>`.
/// 2. Normalize a non-zero `viewBox` origin (`vx vy vw vh` -> `0 0 vw vh`) by wrapping body
///    elements in `<g transform="translate(-vx -vy)">` so the artboard is never misplaced.
/// 3. Convert SVG 2 bare `<use href="#...">` to SVG 1.1 `xlink:href` with `xmlns:xlink`.
/// 4. Simplify multi-font `font-family` stacks to a single font name.
/// 5. Copy inherited text attributes (`font-family`, `font-size`, `font-weight`, `text-anchor`)
///    from parent `<g>` elements explicitly onto `<text>` elements to avoid Illustrator `[STEX]`.
pub fn for_illustrator(svg: &str) -> Result<String> {
    roxmltree::Document::parse_with_options(svg, parse_options()).map_err(|e| anyhow::anyhow!("invalid SVG XML: {e}"))?;
    let mut out = sanitize_duplicate_ids(svg);

    // 1. Rewrite bare <use href="#..."> to xlink:href and simplify multi-value font-family stacks,
    //    and push inherited text attributes from enclosing <g> onto <text>.
    const TEXT_ATTRS: [&str; 4] = ["font-family", "font-size", "font-weight", "text-anchor"];
    let mut needs_xlink = false;
    let mut rebuilt = String::with_capacity(out.len() + 256);
    let mut stack: Vec<(String, Vec<(&'static str, String)>)> = Vec::new();
    let mut pos = 0;

    while let Some(rel) = out[pos..].find('<') {
        let lt = pos + rel;
        rebuilt.push_str(&out[pos..lt]);
        if out[lt..].starts_with("<!--") {
            let Some(end) = out[lt + 4..].find("-->") else {
                rebuilt.push_str(&out[lt..]);
                pos = out.len();
                break;
            };
            let next = lt + 4 + end + 3;
            rebuilt.push_str(&out[lt..next]);
            pos = next;
            continue;
        }
        if out[lt..].starts_with("<![CDATA[") {
            let Some(end) = out[lt + 9..].find("]]>") else {
                rebuilt.push_str(&out[lt..]);
                pos = out.len();
                break;
            };
            let next = lt + 9 + end + 3;
            rebuilt.push_str(&out[lt..next]);
            pos = next;
            continue;
        }
        let Some(gt) = find_tag_end(&out, lt) else {
            rebuilt.push_str(&out[lt..]);
            pos = out.len();
            break;
        };
        let inner = &out[lt + 1..gt];
        pos = gt + 1;
        if inner.starts_with('?') || inner.starts_with('!') {
            rebuilt.push('<');
            rebuilt.push_str(inner);
            rebuilt.push('>');
            continue;
        }
        if let Some(rest) = inner.strip_prefix('/') {
            let close_name = rest.trim();
            if stack.last().map(|(n, _)| n.as_str()) == Some(close_name) {
                stack.pop();
            }
            rebuilt.push('<');
            rebuilt.push_str(inner);
            rebuilt.push('>');
            continue;
        }
        let self_closing = inner.trim_end().ends_with('/');
        let Some(name) = tag_name(inner) else {
            rebuilt.push('<');
            rebuilt.push_str(inner);
            rebuilt.push('>');
            continue;
        };

        let mut tag = inner.to_string();

        // Simplify multi-value font-family fallback stacks anywhere
        if let Some((_, _, vs, ve, val)) = get_attr_value(&tag, "font-family")
            && (val.contains(',') || val.contains('\''))
        {
            let clean = single_font_family(val);
            tag.replace_range(vs..ve, &clean);
        }

        // Convert SVG 2 bare <use href="#..."> to SVG 1.1 xlink:href
        if name == "use" && get_attr_value(&tag, "xlink:href").is_none()
            && let Some((ws, full_end, _, _, val)) = get_attr_value(&tag, "href")
        {
            let rep = format!(" xlink:href=\"{val}\"");
            tag.replace_range(ws..full_end, &rep);
            needs_xlink = true;
        }

        // Track inherited text attributes on <g> (and remove them from <g> only when pushing onto <text>;
        // keeping a record on the stack lets every descendant <text> make them explicit).
        let mut frame_attrs: Vec<(&'static str, String)> = Vec::new();
        if name == "g" {
            for &attr in &TEXT_ATTRS {
                if let Some((ws, full_end, _, _, val)) = get_attr_value(&tag, attr) {
                    frame_attrs.push((attr, val.to_string()));
                    tag.replace_range(ws..full_end, "");
                }
            }
        }

        // On <text>, materialize any inherited text attributes that are not already explicit
        if name == "text" {
            let mut extra = String::new();
            for &attr in &TEXT_ATTRS {
                if get_attr_value(&tag, attr).is_none()
                    && let Some(val) = stack.iter().rev().find_map(|(_, a)| a.iter().find(|(k, _)| *k == attr).map(|(_, v)| v.as_str()))
                {
                    extra.push_str(&format!(" {attr}=\"{val}\""));
                }
            }
            if !extra.is_empty() {
                if let Some(slash) = tag.rfind('/').filter(|&i| tag[i + 1..].trim().is_empty()) {
                    tag.insert_str(slash, &extra);
                } else {
                    tag.push_str(&extra);
                }
            }
        }

        if !self_closing {
            stack.push((name.to_string(), frame_attrs));
        }
        rebuilt.push('<');
        rebuilt.push_str(&tag);
        rebuilt.push('>');
    }
    if pos < out.len() {
        rebuilt.push_str(&out[pos..]);
    }
    out = rebuilt;

    if needs_xlink && !out.contains("xmlns:xlink=") {
        out = set_root_attr(&out, "xmlns:xlink", "http://www.w3.org/1999/xlink");
    }

    // 2. Normalize non-zero viewBox origin so Illustrator places the artboard at (0, 0).
    if let Some([vx, vy, vw, vh]) = root_viewbox(&out)
        && (vx.abs() > 1e-6 || vy.abs() > 1e-6)
        && let Some(root_end) = out.find('>')
        && let Some(close_svg) = out.rfind("</svg>")
        && root_end + 1 < close_svg
    {
        let body = &out[root_end + 1..close_svg];
        // Keep top-level <defs> outside the translate wrapper so references stay clean.
        let (defs_prefix, rest) = if let Some(d_end) = body.find("</defs>") {
            let split = d_end + "</defs>".len();
            (&body[..split], &body[split..])
        } else {
            ("", body)
        };
        let tx = fmt_num(-vx);
        let ty = fmt_num(-vy);
        let wrapped = format!(
            "{}{defs_prefix}\n  <g id=\"limn-artboard\" transform=\"translate({tx} {ty})\">{rest}</g>\n</svg>",
            &out[..=root_end]
        );
        out = set_root_attr(&wrapped, "viewBox", &format!("0 0 {} {}", fmt_num(vw), fmt_num(vh)));
    }

    roxmltree::Document::parse_with_options(&out, parse_options()).map_err(|e| anyhow::anyhow!("Illustrator SVG check failed: {e}"))?;
    Ok(out)
}

/// Elements and attributes that make an SVG active or reach outside it.
pub fn safety(svg: &str) -> Vec<String> {
    let mut found = Vec::new();
    let Ok(doc) = roxmltree::Document::parse_with_options(svg, parse_options()) else { return found };
    for node in doc.descendants().filter(|n| n.is_element()) {
        let tag = node.tag_name().name();
        if matches!(tag, "script" | "foreignObject" | "iframe" | "embed" | "object" | "audio" | "video") {
            found.push(format!("<{tag}> element"));
        }
        for a in node.attributes() {
            let name = a.name();
            let value = a.value().trim();
            if name.starts_with("on") {
                found.push(format!("event handler {name} on <{tag}>"));
            }
            if name == "href" && !value.starts_with('#') && !value.starts_with("data:image/") {
                found.push(format!("external link {value:?} on <{tag}>"));
            }
            if value.contains("url(") && !value.contains("url(#") {
                found.push(format!("external url() in {name} on <{tag}>"));
            }
        }
    }
    found.sort();
    found.dedup();
    found
}

/// Element count and the text labels the model read (`data-ocr`), for the report.
pub fn stats(svg: &str) -> (usize, usize, usize) {
    let Ok(doc) = roxmltree::Document::parse_with_options(svg, parse_options()) else { return (0, 0, 0) };
    let elements = doc.descendants().filter(|n| n.is_element()).count();
    let groups = doc.descendants().filter(|n| n.has_tag_name("g")).count();
    let texts = doc.descendants().filter(|n| n.has_tag_name("text")).count();
    (elements, groups, texts)
}

#[cfg(test)]
mod tests {
    use super::*;

    const CHART: &str = "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"1024\" height=\"1024\" viewBox=\"0 0 1024 1024\">\n  <path fill=\"#fff\" d=\"M0 171H1024V853H0Z\"/>\n</svg>";

    #[test]
    fn extract_takes_the_first_complete_svg() {
        let raw = format!("noise {CHART} trailing");
        assert_eq!(extract(&raw).unwrap(), CHART);
        assert!(extract("<svg width=\"1\">").is_err());
        assert!(extract("<svgx></svgx>").is_err());
    }

    #[test]
    fn crop_sets_the_image_area() {
        // chart.png 1200x800 placed at (0, 342, 2048, 1365) in the 2048 square
        let out = crop_to_image(CHART, (0, 342, 2048, 1365), (1200, 800), 2048);
        assert!(out.contains("viewBox=\"0 171 1024 682.5\""), "{out}");
        assert!(out.contains("width=\"1200\"") && out.contains("height=\"800\""), "{out}");
        assert!(out.contains("d=\"M0 171H1024V853H0Z\""));
    }

    #[test]
    fn safety_names_active_content() {
        let bad = "<svg xmlns=\"http://www.w3.org/2000/svg\"><script>x</script><rect onclick=\"y\"/><image href=\"http://e/x.png\"/><use href=\"#a\"/></svg>";
        let found = safety(bad);
        assert_eq!(found.len(), 3, "{found:?}");
        assert!(safety(CHART).is_empty());
    }

    #[test]
    fn sanitize_duplicate_ids_preserves_defs_and_renames_body_collisions() {
        let colliding = "<svg xmlns=\"http://www.w3.org/2000/svg\"><defs><linearGradient id=\"body\"><stop stop-color=\"#fff\"/></linearGradient></defs><g id=\"body\"><path fill=\"url(#body)\" d=\"M0 0\"/></g></svg>";
        let fixed = sanitize_duplicate_ids(colliding);
        assert!(fixed.contains("<linearGradient id=\"body\">"), "{fixed}");
        assert!(fixed.contains("<g id=\"layer-body\">"), "{fixed}");
        assert!(fixed.contains("fill=\"url(#body)\""), "{fixed}");
        assert!(roxmltree::Document::parse(&fixed).is_ok());

        // non-colliding SVGs stay byte-identical
        assert_eq!(sanitize_duplicate_ids(CHART), CHART);
    }

    #[test]
    fn repair_partial_closes_open_groups_and_drops_truncated_tail() {
        let cut = "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"1024\" height=\"1024\" viewBox=\"0 0 1024 1024\">\n  <g id=\"bg\">\n    <rect width=\"1024\" height=\"1024\" fill=\"#fff\"/>\n    <path d=\"M10 20L30";
        let repaired = repair_partial(cut).expect("repairs cleanly");
        assert!(repaired.ends_with("</g></svg>"), "{repaired}");
        assert!(!repaired.contains("M10 20L30"), "{repaired}");
        let (elements, groups, _) = stats(&repaired);
        assert_eq!((elements, groups), (3, 1));

        // empty root without drawn elements fails cleanly
        assert!(repair_partial("<svg xmlns=\"http://www.w3.org/2000/svg\">").is_err());
    }

    #[test]
    fn for_illustrator_fixes_origin_use_href_and_inherited_text_attrs() {
        let input = "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"1200\" height=\"800\" viewBox=\"0 171 1024 682.5\">\n  <defs><path id=\"dot\" d=\"M0 0h4v4H0z\"/></defs>\n  <g id=\"labels\" font-family=\"'Arial', 'Helvetica', sans-serif\" font-size=\"24\" text-anchor=\"middle\">\n    <text x=\"100\" y=\"200\">Hello</text>\n    <use href=\"#dot\" x=\"10\" y=\"10\"/>\n  </g>\n</svg>";
        let ai = for_illustrator(input).expect("valid Illustrator SVG");
        assert!(ai.contains("viewBox=\"0 0 1024 682.5\""), "{ai}");
        assert!(ai.contains("transform=\"translate(0 -171)\""), "{ai}");
        assert!(ai.contains("xmlns:xlink=\"http://www.w3.org/1999/xlink\""), "{ai}");
        assert!(ai.contains("xlink:href=\"#dot\""), "{ai}");
        assert!(ai.contains("font-family=\"Arial\""), "{ai}");
        assert!(ai.contains("<text x=\"100\" y=\"200\" font-family=\"Arial\" font-size=\"24\" text-anchor=\"middle\">"), "{ai}");
        assert!(!ai.contains("<g id=\"labels\" font-family"), "{ai}");
    }
}
