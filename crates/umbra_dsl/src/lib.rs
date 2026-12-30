#![forbid(unsafe_code)]

use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Span {
    pub line: usize,
    pub column: usize,
    pub offset: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Severity {
    Error,
    Warning,
    Info,
}

impl fmt::Display for Severity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Severity::Error => write!(f, "error"),
            Severity::Warning => write!(f, "warning"),
            Severity::Info => write!(f, "info"),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Diagnostic {
    pub code: &'static str,
    pub severity: Severity,
    pub message: String,
    pub span: Span,
    pub hint: Option<String>,
}

impl Diagnostic {
    pub fn error(code: &'static str, message: impl Into<String>, span: Span) -> Self {
        Self {
            code,
            severity: Severity::Error,
            message: message.into(),
            span,
            hint: None,
        }
    }

    pub fn with_hint(mut self, hint: impl Into<String>) -> Self {
        self.hint = Some(hint.into());
        self
    }

    pub fn render_human(&self, source: &str) -> String {
        let mut out = format!(
            "{}[{}] at {}:{}: {}",
            self.severity, self.code, self.span.line, self.span.column, self.message
        );
        if let Some(hint) = &self.hint {
            out.push_str(&format!("\n  hint: {hint}"));
        }
        if let Some(line_text) = source.lines().nth(self.span.line.saturating_sub(1)) {
            let caret = " ".repeat(self.span.column.saturating_sub(1));
            out.push_str(&format!("\n  {}\n  {}^", line_text, caret));
        }
        out
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokenKind {
    Ident,
    Number,
    String,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Semicolon,
    Comma,
    Eof,
}

#[derive(Clone, Debug)]
pub struct Token {
    pub kind: TokenKind,
    pub text: String,
    pub span: Span,
}

pub fn lex(src: &str) -> Result<Vec<Token>, Vec<Diagnostic>> {
    let bytes = src.as_bytes();
    let mut i = 0usize;
    let mut line = 1usize;
    let mut col = 1usize;
    let mut tokens = Vec::new();
    let mut errors = Vec::new();

    while i < bytes.len() {
        let c = bytes[i];
        if c == b'\n' {
            i += 1;
            line += 1;
            col = 1;
            continue;
        }
        if c == b' ' || c == b'\t' || c == b'\r' {
            i += 1;
            col += 1;
            continue;
        }
        if c == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        let span = Span {
            line,
            column: col,
            offset: i,
        };
        match c {
            b'{' => push(&mut tokens, TokenKind::LBrace, "{", span, &mut i, &mut col),
            b'}' => push(&mut tokens, TokenKind::RBrace, "}", span, &mut i, &mut col),
            b'[' => push(
                &mut tokens,
                TokenKind::LBracket,
                "[",
                span,
                &mut i,
                &mut col,
            ),
            b']' => push(
                &mut tokens,
                TokenKind::RBracket,
                "]",
                span,
                &mut i,
                &mut col,
            ),
            b';' => push(
                &mut tokens,
                TokenKind::Semicolon,
                ";",
                span,
                &mut i,
                &mut col,
            ),
            b',' => push(&mut tokens, TokenKind::Comma, ",", span, &mut i, &mut col),
            b'"' => {
                i += 1;
                col += 1;
                let mut value = String::new();
                let mut closed = false;
                while i < bytes.len() {
                    if bytes[i] == b'"' {
                        closed = true;
                        i += 1;
                        col += 1;
                        break;
                    }
                    if bytes[i] == b'\\' && i + 1 < bytes.len() {
                        i += 1;
                        col += 1;
                        let esc = match bytes[i] {
                            b'"' => '"',
                            b'\\' => '\\',
                            b'n' => '\n',
                            b't' => '\t',
                            b'r' => '\r',
                            other => other as char,
                        };
                        value.push(esc);
                        i += 1;
                        col += 1;
                        continue;
                    }
                    if bytes[i] == b'\n' {
                        line += 1;
                        col = 1;
                    } else {
                        col += 1;
                    }
                    let ch = src[i..].chars().next().unwrap();
                    value.push(ch);
                    i += ch.len_utf8();
                }
                if !closed {
                    errors.push(Diagnostic::error(
                        "DSL001",
                        "unterminated string literal",
                        span,
                    ));
                } else {
                    tokens.push(Token {
                        kind: TokenKind::String,
                        text: value,
                        span,
                    });
                }
            }
            b'0'..=b'9' | b'-' | b'+' | b'.' => {
                let start = i;
                if c == b'-' || c == b'+' {
                    i += 1;
                    col += 1;
                }
                let mut has_digit = i > start && bytes[start].is_ascii_digit();
                while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'.') {
                    if bytes[i].is_ascii_digit() {
                        has_digit = true;
                    }
                    i += 1;
                    col += 1;
                }
                if has_digit && i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
                    i += 1;
                    col += 1;
                    if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
                        i += 1;
                        col += 1;
                    }
                    while i < bytes.len() && bytes[i].is_ascii_digit() {
                        i += 1;
                        col += 1;
                    }
                }
                let text = src[start..i].to_string();
                if !has_digit || text.parse::<f32>().is_err() {
                    errors.push(Diagnostic::error(
                        "DSL001",
                        format!("invalid number '{text}'"),
                        span,
                    ));
                } else {
                    tokens.push(Token {
                        kind: TokenKind::Number,
                        text,
                        span,
                    });
                }
            }
            b'a'..=b'z' | b'A'..=b'Z' | b'_' => {
                let start = i;
                while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                    col += 1;
                }
                tokens.push(Token {
                    kind: TokenKind::Ident,
                    text: src[start..i].to_string(),
                    span,
                });
            }
            _ => {
                let ch = src[i..].chars().next().unwrap();
                errors.push(Diagnostic::error(
                    "DSL001",
                    format!("unexpected character '{ch}'"),
                    span,
                ));
                i += ch.len_utf8();
                col += 1;
            }
        }
    }
    tokens.push(Token {
        kind: TokenKind::Eof,
        text: String::new(),
        span: Span {
            line,
            column: col,
            offset: i,
        },
    });

    if errors.is_empty() {
        Ok(tokens)
    } else {
        Err(errors)
    }
}

fn push(
    tokens: &mut Vec<Token>,
    kind: TokenKind,
    text: &str,
    span: Span,
    i: &mut usize,
    col: &mut usize,
) {
    tokens.push(Token {
        kind,
        text: text.to_string(),
        span,
    });
    *i += 1;
    *col += 1;
}

#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Number(f32),
    String(String),
    Ident(String),
    List(Vec<Value>),
}

impl Value {
    pub fn as_number(&self) -> Option<f32> {
        match self {
            Value::Number(n) => Some(*n),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Value::Ident(s) | Value::String(s) if s == "true" => Some(true),
            Value::Ident(s) | Value::String(s) if s == "false" => Some(false),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::String(s) | Value::Ident(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_list(&self) -> Option<&[Value]> {
        match self {
            Value::List(items) => Some(items.as_slice()),
            _ => None,
        }
    }

    pub fn as_vec3(&self) -> Option<[f32; 3]> {
        match self {
            Value::List(items) if items.len() == 3 => Some([
                items[0].as_number()?,
                items[1].as_number()?,
                items[2].as_number()?,
            ]),
            _ => None,
        }
    }

    pub fn as_vec4(&self) -> Option<[f32; 4]> {
        match self {
            Value::List(items) if items.len() == 4 => Some([
                items[0].as_number()?,
                items[1].as_number()?,
                items[2].as_number()?,
                items[3].as_number()?,
            ]),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Entry {
    pub key: String,
    pub value: Value,
    pub span: Span,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StatementKind {
    Scene,
    Render,
    Camera,
    Material,
    Part,
    Group,
    Instance,
    Light,
    Environment,
    Import,
    Animate,
    Skeleton,
}

impl StatementKind {
    pub fn from_keyword(kw: &str) -> Option<Self> {
        match kw {
            "scene" => Some(Self::Scene),
            "render" => Some(Self::Render),
            "camera" => Some(Self::Camera),
            "material" => Some(Self::Material),
            "part" => Some(Self::Part),
            "group" => Some(Self::Group),
            "instance" => Some(Self::Instance),
            "light" => Some(Self::Light),
            "environment" => Some(Self::Environment),
            "import" => Some(Self::Import),
            "animate" => Some(Self::Animate),
            "skeleton" => Some(Self::Skeleton),
            _ => None,
        }
    }

    pub fn allowed_keys(self) -> &'static [&'static str] {
        match self {
            Self::Scene => &[],
            Self::Render => &[
                "width",
                "height",
                "samples",
                "seed",
                "tonemap",
                "max_bounces",
                "output",
                "backend",
                "denoise",
                "restir",
            ],
            Self::Camera => &[
                "type",
                "pos",
                "target",
                "up",
                "fov",
                "size",
                "aperture",
                "focus_distance",
            ],
            Self::Material => &[
                "base",
                "metallic",
                "roughness",
                "emission",
                "emission_strength",
                "opacity",
                "ior",
                "transmission",
                "dispersion",
                "clearcoat",
                "clearcoat_roughness",
                "base_texture",
                "roughness_texture",
                "metallic_texture",
                "normal_texture",
                "emission_texture",
                "node",
            ],
            Self::Part => &[
                "mesh",
                "material",
                "pos",
                "rot",
                "scale",
                "bevel",
                "array",
                "radial_array",
                "mirror",
                "union",
                "subtract",
                "intersect",
                "weld",
                "repair",
                "manifold",
                "visible",
                "check_self_intersection",
                "min_wall_thickness",
                "skeleton",
                "skin",
                "morph",
            ],
            Self::Instance => &["mesh", "material", "pos", "rot", "scale", "visible"],
            Self::Group => &["pos", "rot", "scale"],
            Self::Light => &[
                "type",
                "shape",
                "pos",
                "rot",
                "direction",
                "angle",
                "color",
                "power",
                "radius",
            ],
            Self::Environment => &[
                "color",
                "strength",
                "hdri",
                "sky",
                "sun_direction",
                "turbidity",
                "fog_density",
            ],
            Self::Import => &["path", "as"],
            Self::Animate => &[
                "pos",
                "rot",
                "scale",
                "target",
                "fov",
                "morph",
                "interpolation",
            ],
            Self::Skeleton => &["bone"],
        }
    }

    pub fn requires_name(self) -> bool {
        matches!(
            self,
            Self::Camera
                | Self::Material
                | Self::Part
                | Self::Group
                | Self::Instance
                | Self::Light
                | Self::Import
                | Self::Animate
                | Self::Skeleton
        )
    }
}

#[derive(Clone, Debug)]
pub struct Statement {
    pub kind: StatementKind,
    pub name: Option<String>,
    pub entries: Vec<Entry>,
    pub children: Vec<Statement>,
    pub span: Span,
}

#[derive(Clone, Debug, Default)]
pub struct Document {
    pub title: Option<String>,
    pub statements: Vec<Statement>,
}

pub fn parse(src: &str) -> Result<Document, Vec<Diagnostic>> {
    let tokens = lex(src)?;
    let mut p = Parser {
        tokens,
        pos: 0,
        errors: Vec::new(),
    };
    let doc = p.parse_document();
    validate(&doc, &mut p.errors);
    if p.errors.is_empty() {
        Ok(doc)
    } else {
        Err(p.errors)
    }
}

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
    errors: Vec<Diagnostic>,
}

impl Parser {
    fn peek(&self) -> &Token {
        &self.tokens[self.pos.min(self.tokens.len() - 1)]
    }

    fn advance(&mut self) -> Token {
        let t = self.peek().clone();
        if self.pos + 1 < self.tokens.len() {
            self.pos += 1;
        }
        t
    }

    fn parse_document(&mut self) -> Document {
        let mut doc = Document::default();
        while self.peek().kind != TokenKind::Eof {
            match self.parse_statement(true, 0) {
                Some(Statement {
                    kind: StatementKind::Scene,
                    name,
                    children,
                    ..
                }) => {
                    doc.title = name;
                    doc.statements.extend(children);
                }
                Some(stmt) => doc.statements.push(stmt),
                None => {
                    let t = self.peek().clone();
                    self.errors.push(Diagnostic::error(
                        "DSL002",
                        format!("unexpected token '{}' at top level", t.text),
                        t.span,
                    ));
                    self.advance();
                }
            }
        }
        doc
    }

    fn parse_statement(&mut self, top_level: bool, depth: usize) -> Option<Statement> {
        const MAX_NESTING_DEPTH: usize = 64;
        let kw = self.peek().clone();
        if kw.kind != TokenKind::Ident {
            return None;
        }
        let kind = StatementKind::from_keyword(&kw.text)?;
        if !top_level && matches!(kind, StatementKind::Scene | StatementKind::Import) {
            return None;
        }
        self.advance();
        if depth > MAX_NESTING_DEPTH {
            self.errors.push(Diagnostic::error(
                "DSL006",
                format!("group nesting exceeds maximum depth of {MAX_NESTING_DEPTH}"),
                kw.span,
            ));
            return Some(Statement {
                kind,
                name: None,
                entries: Vec::new(),
                children: Vec::new(),
                span: kw.span,
            });
        }
        let mut name = None;

        if kind == StatementKind::Import {
            let path = match self.peek().kind {
                TokenKind::String => self.advance().text,
                _ => {
                    self.errors.push(Diagnostic::error(
                        "DSL002",
                        "expected quoted asset path after 'import'",
                        self.peek().span,
                    ));
                    String::new()
                }
            };
            if self.peek().text == "as" {
                self.advance();
                name = Some(self.advance().text);
            }
            self.skip_semicolon();
            return Some(Statement {
                kind,
                name,
                entries: vec![Entry {
                    key: "path".into(),
                    value: Value::String(path),
                    span: kw.span,
                }],
                children: Vec::new(),
                span: kw.span,
            });
        }

        if kind.requires_name() {
            let t = self.peek().clone();
            if matches!(t.kind, TokenKind::Ident | TokenKind::String) {
                name = Some(self.advance().text);
            } else {
                self.errors.push(Diagnostic::error(
                    "DSL002",
                    format!("expected name after '{}'", kw.text),
                    t.span,
                ));
            }
        } else if kind == StatementKind::Scene
            && matches!(self.peek().kind, TokenKind::String | TokenKind::Ident)
        {
            name = Some(self.advance().text);
        }

        if self.peek().kind != TokenKind::LBrace {
            self.errors.push(Diagnostic::error(
                "DSL002",
                format!("expected '{{' after '{}'", kw.text),
                self.peek().span,
            ));
            return Some(Statement {
                kind,
                name,
                entries: Vec::new(),
                children: Vec::new(),
                span: kw.span,
            });
        }
        self.advance();

        let mut entries = Vec::new();
        let mut children = Vec::new();
        while self.peek().kind != TokenKind::RBrace && self.peek().kind != TokenKind::Eof {
            if matches!(kind, StatementKind::Scene | StatementKind::Group)
                && self.peek().kind == TokenKind::Ident
                && StatementKind::from_keyword(&self.peek().text).is_some()
            {
                if let Some(child) = self.parse_statement(false, depth + 1) {
                    children.push(child);
                }
                continue;
            }
            match self.parse_entry() {
                Some(e) => entries.push(e),
                None => {
                    let t = self.peek().clone();
                    self.errors.push(Diagnostic::error(
                        "DSL002",
                        format!("expected entry or statement, found '{}'", t.text),
                        t.span,
                    ));
                    self.advance();
                }
            }
        }
        if self.peek().kind == TokenKind::RBrace {
            self.advance();
        }
        self.skip_semicolon();
        Some(Statement {
            kind,
            name,
            entries,
            children,
            span: kw.span,
        })
    }

    fn skip_semicolon(&mut self) {
        if self.peek().kind == TokenKind::Semicolon {
            self.advance();
        }
    }

    fn parse_entry(&mut self) -> Option<Entry> {
        let key = self.peek().clone();
        if key.kind != TokenKind::Ident {
            return None;
        }
        self.advance();
        let mut values = Vec::new();
        while self.peek().kind != TokenKind::Semicolon
            && self.peek().kind != TokenKind::RBrace
            && self.peek().kind != TokenKind::Eof
        {
            if self.peek().kind == TokenKind::Comma {
                self.advance();
                continue;
            }
            match self.parse_value() {
                Some(v) => values.push(v),
                None => break,
            }
        }
        if self.peek().kind == TokenKind::Semicolon {
            self.advance();
        }
        let value = if values.len() == 1 {
            values.pop().unwrap()
        } else {
            Value::List(values)
        };
        Some(Entry {
            key: key.text,
            value,
            span: key.span,
        })
    }

    fn parse_value(&mut self) -> Option<Value> {
        let t = self.peek().clone();
        match t.kind {
            TokenKind::Number => {
                self.advance();
                Some(Value::Number(t.text.parse().unwrap_or(0.0)))
            }
            TokenKind::String => {
                self.advance();
                Some(Value::String(t.text))
            }
            TokenKind::Ident => {
                self.advance();
                Some(Value::Ident(t.text))
            }
            TokenKind::LBracket => {
                self.advance();
                let mut items = Vec::new();
                while self.peek().kind != TokenKind::RBracket && self.peek().kind != TokenKind::Eof
                {
                    if self.peek().kind == TokenKind::Comma {
                        self.advance();
                        continue;
                    }
                    if let Some(v) = self.parse_value() {
                        items.push(v);
                    } else {
                        break;
                    }
                }
                if self.peek().kind == TokenKind::RBracket {
                    self.advance();
                } else {
                    self.errors.push(Diagnostic::error(
                        "DSL002",
                        "expected ']'",
                        self.peek().span,
                    ));
                }
                Some(Value::List(items))
            }
            _ => None,
        }
    }
}

fn validate(doc: &Document, errors: &mut Vec<Diagnostic>) {
    let mut seen = std::collections::HashSet::new();
    for stmt in &doc.statements {
        validate_stmt(stmt, &mut seen, errors);
    }
}

fn validate_stmt(
    stmt: &Statement,
    seen: &mut std::collections::HashSet<String>,
    errors: &mut Vec<Diagnostic>,
) {
    let allowed = stmt.kind.allowed_keys();
    for entry in &stmt.entries {
        if !allowed.contains(&entry.key.as_str()) {
            let candidates = suggest(&entry.key, allowed);
            let hint = match candidates.first() {
                Some(best) => format!("did you mean '{best}'?"),
                None => format!("valid keys: {}", allowed.join(", ")),
            };
            errors.push(
                Diagnostic::error(
                    "DSL002",
                    format!("unknown key '{}' in '{}'", entry.key, keyword(stmt.kind)),
                    entry.span,
                )
                .with_hint(hint),
            );
        }
    }
    if !matches!(stmt.kind, StatementKind::Instance | StatementKind::Animate) {
        if let Some(name) = &stmt.name {
            let scope = format!("{:?}:{}", stmt.kind, name);
            if !seen.insert(scope) {
                errors.push(
                    Diagnostic::error("DSL005", format!("duplicate name '{name}'"), stmt.span)
                        .with_hint("give each named item a unique name"),
                );
            }
        }
    }
    for child in &stmt.children {
        validate_stmt(child, seen, errors);
    }
}

fn keyword(kind: StatementKind) -> &'static str {
    match kind {
        StatementKind::Scene => "scene",
        StatementKind::Render => "render",
        StatementKind::Camera => "camera",
        StatementKind::Material => "material",
        StatementKind::Part => "part",
        StatementKind::Group => "group",
        StatementKind::Instance => "instance",
        StatementKind::Light => "light",
        StatementKind::Environment => "environment",
        StatementKind::Import => "import",
        StatementKind::Animate => "animate",
        StatementKind::Skeleton => "skeleton",
    }
}

fn suggest(input: &str, candidates: &[&str]) -> Vec<String> {
    let mut scored: Vec<(usize, &str)> = candidates
        .iter()
        .map(|&c| (levenshtein(input, c), c))
        .collect();
    scored.sort_by_key(|(d, _)| *d);
    scored
        .into_iter()
        .filter(|(d, _)| *d <= 3)
        .take(2)
        .map(|(_, c)| c.to_string())
        .collect()
}

fn levenshtein(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.iter().enumerate() {
        let mut curr = vec![i + 1];
        for (j, cb) in b.iter().enumerate() {
            let cost = usize::from(ca != cb);
            curr.push((prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost));
        }
        prev = curr;
    }
    prev[b.len()]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_sample_scene() {
        let src = r#"
        scene "Test" {
            render { width 640; height 480; samples 16; seed 42; }
            camera main { pos [0, 1, 4]; target [0, 1, 0]; fov 40; }
            material gold { base [1, 0.77, 0.34]; metallic 1.0; roughness 0.15; }
            part "ball" { mesh sphere 0.6; material gold; pos [0, 0.6, 0]; }
            light ceiling { type area; shape rect [1, 1]; pos [0, 3, 0]; color [1, 1, 1]; power 60; }
            environment { color [0.02, 0.02, 0.03]; }
        }
        "#;
        let doc = parse(src).unwrap();
        assert_eq!(doc.title.as_deref(), Some("Test"));
        assert_eq!(doc.statements.len(), 6);
    }

    #[test]
    fn unknown_key_suggests_fix() {
        let err = parse("material gold { roughnes 0.5; }").unwrap_err();
        assert_eq!(err[0].code, "DSL002");
        assert!(err[0].hint.as_deref().unwrap().contains("roughness"));
        assert_eq!(err[0].span.line, 1);
    }

    #[test]
    fn comments_and_multiline_values() {
        let src = "// leading\npart \"a\" {\n  pos [\n    1, 2, 3\n  ];\n}\n";
        let doc = parse(src).unwrap();
        assert_eq!(
            doc.statements[0].entries[0].value.as_vec3(),
            Some([1.0, 2.0, 3.0])
        );
    }

    #[test]
    fn duplicate_names_rejected() {
        let err = parse("material a {}\nmaterial a {}").unwrap_err();
        assert!(err.iter().any(|d| d.code == "DSL005"));
    }

    #[test]
    fn scientific_notation_and_string_escapes_work() {
        let src = r#"
            material m { roughness 1.5e-2; }
            part "a\"b\\c" { mesh box 1e0 2.0e+0 5e-1; material m; }
        "#;
        let doc = parse(src).unwrap();
        assert!((doc.statements[0].entries[0].value.as_number().unwrap() - 0.015).abs() < 1e-6);
        assert_eq!(doc.statements[1].name.as_deref(), Some("a\"b\\c"));
    }

    #[test]
    fn excessive_group_nesting_is_rejected() {
        let mut src = String::new();
        for i in 0..70 {
            src.push_str(&format!("group \"g{i}\" {{ "));
        }
        for _ in 0..70 {
            src.push_str("} ");
        }
        let err = parse(&src).unwrap_err();
        assert!(err.iter().any(|d| d.code == "DSL006"));
    }

    #[test]
    fn parses_animate_blocks_and_allows_duplicate_targets() {
        let src = r#"
            part "cube" { mesh box 1; pos [0, 0, 0]; }
            animate "cube" {
                interpolation linear;
                pos 0 [0, 0, 0];
                pos 10 [5, 0, 0];
                rot 0 [0, 0, 0];
                rot 10 [0, 90, 0];
            }
            animate "cube" {
                interpolation step;
                scale 0 [1, 1, 1];
                scale 5 [2, 2, 2];
            }
        "#;
        let doc = parse(src).unwrap();
        assert_eq!(doc.statements.len(), 3);
        assert_eq!(doc.statements[1].kind, StatementKind::Animate);
        assert_eq!(doc.statements[2].kind, StatementKind::Animate);
        let mut errs = Vec::new();
        validate(&doc, &mut errs);
        assert!(errs.is_empty(), "{errs:?}");
    }
}
