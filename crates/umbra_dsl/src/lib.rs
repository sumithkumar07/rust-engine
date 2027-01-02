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

/// Fallback hint per diagnostic family, so no error reaches an agent
/// without a next step. Specific call sites override via `with_hint`.
fn default_hint(code: &str) -> &'static str {
    match &code[..code.len().min(3)] {
        "DSL" => "run `umbra spec` for valid syntax and keys",
        "SCN" => "inspect scene.audit in the JSON report, then adjust the scene",
        "GEO" => "check the mesh/part geometry named in the message",
        "MAT" => "check the material definition named in the message",
        "IO0" | "IO" => "check the path exists and is writable/readable",
        "RND" => "check render settings (resolution/samples/backend) and retry",
        "MOV" => "see docs/DSL.md (.movie format) or `umbra spec`",
        "CHR" => "check the character/play block named in the message",
        "AST" => "run `umbra spec` for the asset library list",
        "AUD" => "check the audio clip named in the message (length/format)",
        _ => "run `umbra check --json` for structured diagnostics",
    }
}

impl Diagnostic {
    pub fn error(code: &'static str, message: impl Into<String>, span: Span) -> Self {
        Self {
            code,
            severity: Severity::Error,
            message: message.into(),
            span,
            hint: Some(default_hint(code).to_string()),
        }
    }

    pub fn warning(code: &'static str, message: impl Into<String>, span: Span) -> Self {
        Self {
            code,
            severity: Severity::Warning,
            message: message.into(),
            span,
            hint: Some(default_hint(code).to_string()),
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
    LParen,
    RParen,
    Plus,
    Minus,
    Star,
    Slash,
    Equal,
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
            b'(' => push(&mut tokens, TokenKind::LParen, "(", span, &mut i, &mut col),
            b')' => push(&mut tokens, TokenKind::RParen, ")", span, &mut i, &mut col),
            b'+' => push(&mut tokens, TokenKind::Plus, "+", span, &mut i, &mut col),
            b'-' => push(&mut tokens, TokenKind::Minus, "-", span, &mut i, &mut col),
            b'*' => push(&mut tokens, TokenKind::Star, "*", span, &mut i, &mut col),
            b'/' => push(&mut tokens, TokenKind::Slash, "/", span, &mut i, &mut col),
            b'=' => push(&mut tokens, TokenKind::Equal, "=", span, &mut i, &mut col),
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
            b'0'..=b'9' | b'.' => {
                let start = i;
                let mut has_digit = false;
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
                while i < bytes.len()
                    && (bytes[i].is_ascii_alphanumeric()
                        || bytes[i] == b'_'
                        || (bytes[i] == b'.'
                            && i + 1 < bytes.len()
                            && (bytes[i + 1].is_ascii_alphabetic() || bytes[i + 1] == b'_')))
                {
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
        Err(cap_diagnostics(errors))
    }
}

/// Bound diagnostic volume: a nesting/invalid-char bomb must not turn
/// into megabytes of near-identical errors for the agent to read.
fn cap_diagnostics(mut errors: Vec<Diagnostic>) -> Vec<Diagnostic> {
    const MAX_DIAGNOSTICS: usize = 100;
    if errors.len() > MAX_DIAGNOSTICS {
        let extra = errors.len() - MAX_DIAGNOSTICS;
        errors.truncate(MAX_DIAGNOSTICS);
        errors.push(Diagnostic::error(
            "DSL006",
            format!("...and {extra} more diagnostics (truncated)"),
            Span::default(),
        ));
    }
    errors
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
    Audio,
    Overlay,
    Emitter,
    Character,
    Play,
}

impl StatementKind {
    pub const ALL: &'static [Self] = &[
        Self::Scene,
        Self::Render,
        Self::Camera,
        Self::Material,
        Self::Part,
        Self::Group,
        Self::Instance,
        Self::Light,
        Self::Environment,
        Self::Import,
        Self::Animate,
        Self::Skeleton,
        Self::Audio,
        Self::Overlay,
        Self::Emitter,
        Self::Character,
        Self::Play,
    ];

    pub fn keyword(self) -> &'static str {
        match self {
            Self::Scene => "scene",
            Self::Render => "render",
            Self::Camera => "camera",
            Self::Material => "material",
            Self::Part => "part",
            Self::Group => "group",
            Self::Instance => "instance",
            Self::Light => "light",
            Self::Environment => "environment",
            Self::Import => "import",
            Self::Animate => "animate",
            Self::Skeleton => "skeleton",
            Self::Audio => "audio",
            Self::Overlay => "overlay",
            Self::Emitter => "emitter",
            Self::Character => "character",
            Self::Play => "play",
        }
    }

    pub fn from_keyword(kw: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|k| k.keyword() == kw)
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
                "exposure",
                "max_bounces",
                "output",
                "backend",
                "denoise",
                "restir",
                "neural",
                "upscale",
                "shutter",
                "fps",
                "bpm",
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
                "exposure",
                "track",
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
                "on",
                "ground",
                "subdiv",
                "bevel",
                "taper",
                "bend",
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
                "physics",
                "mass",
                "restitution",
                "friction",
                "velocity",
                "track",
                "attach",
            ],
            Self::Instance => &[
                "mesh", "material", "pos", "rot", "scale", "on", "ground", "visible", "track",
            ],
            Self::Group => &["pos", "rot", "scale", "on", "ground", "track", "attach"],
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
                "track",
            ],
            Self::Environment => &[
                "color",
                "strength",
                "hdri",
                "sky",
                "sun_direction",
                "turbidity",
                "fog_density",
                "ground_fade",
                "gravity",
            ],
            Self::Import => &["path", "as"],
            Self::Animate => &[
                "pos",
                "rot",
                "scale",
                "target",
                "fov",
                "morph",
                "power",
                "color",
                "base",
                "emission",
                "emission_strength",
                "roughness",
                "metallic",
                "opacity",
                "interpolation",
            ],
            Self::Skeleton => &["bone", "ik"],
            Self::Audio => &[
                "type", "path", "synth", "freq", "frame", "beat", "duration", "gain", "pan",
                "fade_in", "fade_out",
            ],
            Self::Overlay => &[
                "type",
                "text",
                "color",
                "bg",
                "start_frame",
                "end_frame",
                "start_beat",
                "end_beat",
                "fade",
                "size",
                "pos",
                "align",
            ],
            Self::Emitter => &[
                "shape",
                "size",
                "material",
                "pos",
                "dir",
                "spread",
                "speed",
                "gravity",
                "rate",
                "count",
                "lifetime",
                "start_frame",
                "seed",
            ],
            Self::Character => &[
                "height",
                "leg",
                "arm",
                "shoulder_width",
                "hip_width",
                "pos",
                "rot",
            ],
            Self::Play => &[
                "clip",
                "from",
                "to",
                "speed",
                "amplitude",
                "crossfade",
                "move",
                "yaw",
                "pitch",
            ],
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
                | Self::Audio
                | Self::Overlay
                | Self::Emitter
                | Self::Character
                | Self::Play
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

pub const MAX_SOURCE_BYTES: usize = 8 * 1024 * 1024;
const MAX_VALUE_DEPTH: usize = 64;
const MAX_EXPR_DEPTH: usize = 128;

pub fn parse(src: &str) -> Result<Document, Vec<Diagnostic>> {
    if src.len() > MAX_SOURCE_BYTES {
        return Err(vec![Diagnostic::error(
            "DSL006",
            format!("scene source exceeds {MAX_SOURCE_BYTES} byte limit"),
            Span::default(),
        )]);
    }
    let tokens = lex(src)?;
    let mut p = Parser {
        tokens,
        pos: 0,
        errors: Vec::new(),
        vars: std::collections::HashMap::new(),
        value_depth: 0,
        expr_depth: 0,
    };
    let doc = p.parse_document();
    validate(&doc, &mut p.errors);
    if p.errors.is_empty() {
        Ok(doc)
    } else {
        Err(cap_diagnostics(p.errors))
    }
}

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
    errors: Vec<Diagnostic>,
    vars: std::collections::HashMap<String, Value>,
    value_depth: usize,
    expr_depth: usize,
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
            if self.peek().kind == TokenKind::Ident && self.peek().text == "let" {
                self.parse_let();
                continue;
            }
            match self.parse_statement(true, 0) {
                Some(Statement {
                    kind: StatementKind::Scene,
                    name,
                    entries,
                    children,
                    ..
                }) => {
                    // `scene` is a container only: entries directly inside it
                    // (e.g. a typo'd `widht 640;`) must not be silently
                    // discarded. Suggest the closest known key anywhere.
                    let all_keys: Vec<&str> = StatementKind::ALL
                        .iter()
                        .flat_map(|k| k.allowed_keys().iter().copied())
                        .collect();
                    for entry in &entries {
                        let hint = match suggest(&entry.key, &all_keys).first() {
                            Some(best) => format!(
                                "did you mean '{best}'? move it into the block that owns '{best}' (e.g. render {{ {best} ...; }})"
                            ),
                            None => "scene takes no entries; put settings in render/camera/material/part/light/environment blocks".to_string(),
                        };
                        self.errors.push(
                            Diagnostic::error(
                                "DSL002",
                                format!("unknown key '{}' in 'scene'", entry.key),
                                entry.span,
                            )
                            .with_hint(hint),
                        );
                    }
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
        if (depth > 0 && kind == StatementKind::Scene)
            || (!top_level && kind == StatementKind::Import)
        {
            self.errors.push(Diagnostic::error(
                "DSL002",
                format!("'{}' is not allowed inside this block", kind.keyword()),
                kw.span,
            ));
            self.advance();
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
                && self.peek().text == "let"
            {
                self.parse_let();
                continue;
            }
            if matches!(kind, StatementKind::Scene | StatementKind::Group)
                && self.peek().kind == TokenKind::Ident
                && StatementKind::from_keyword(&self.peek().text).is_some()
            {
                if let Some(child) = self.parse_statement(kind == StatementKind::Scene, depth + 1) {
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

    fn parse_let(&mut self) {
        let kw = self.advance();
        let name = self.peek().clone();
        if name.kind != TokenKind::Ident {
            self.errors.push(Diagnostic::error(
                "DSL002",
                "expected variable name after 'let'",
                name.span,
            ));
            while !matches!(self.peek().kind, TokenKind::Semicolon | TokenKind::Eof) {
                self.advance();
            }
            self.skip_semicolon();
            return;
        }
        self.advance();
        if self.peek().kind != TokenKind::Equal {
            self.errors.push(Diagnostic::error(
                "DSL002",
                format!("expected '=' after 'let {}'", name.text),
                self.peek().span,
            ));
            while !matches!(self.peek().kind, TokenKind::Semicolon | TokenKind::Eof) {
                self.advance();
            }
            self.skip_semicolon();
            return;
        }
        self.advance();
        let mut values = Vec::new();
        while !matches!(
            self.peek().kind,
            TokenKind::Semicolon | TokenKind::RBrace | TokenKind::Eof
        ) {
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
        } else {
            self.errors.push(Diagnostic::error(
                "DSL002",
                "expected ';' after let binding",
                kw.span,
            ));
        }
        let val = if values.len() == 1 {
            values.pop().unwrap()
        } else {
            Value::List(values)
        };
        self.vars.insert(name.text, val);
    }

    fn parse_value(&mut self) -> Option<Value> {
        let t = self.peek().clone();
        match t.kind {
            TokenKind::Number | TokenKind::LParen | TokenKind::Plus | TokenKind::Minus => {
                self.parse_expr().map(Value::Number)
            }
            TokenKind::String => {
                self.advance();
                Some(Value::String(t.text))
            }
            TokenKind::Ident => {
                if let Some(bound) = self.vars.get(&t.text).cloned() {
                    if let Value::Number(_) = bound {
                        return self.parse_expr().map(Value::Number);
                    }
                    self.advance();
                    return Some(bound);
                }
                self.advance();
                Some(Value::Ident(t.text))
            }
            TokenKind::LBracket => {
                if self.value_depth >= MAX_VALUE_DEPTH {
                    self.errors.push(Diagnostic::error(
                        "DSL006",
                        format!("list nesting exceeds maximum depth of {MAX_VALUE_DEPTH}"),
                        t.span,
                    ));
                    self.advance();
                    return Some(Value::List(Vec::new()));
                }
                self.advance();
                self.value_depth += 1;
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
                self.value_depth -= 1;
                Some(Value::List(items))
            }
            _ => None,
        }
    }

    fn parse_expr(&mut self) -> Option<f32> {
        let mut lhs = self.parse_term()?;
        while matches!(self.peek().kind, TokenKind::Plus | TokenKind::Minus) {
            let op = self.advance();
            let rhs = self.parse_term()?;
            lhs = match op.kind {
                TokenKind::Plus => lhs + rhs,
                TokenKind::Minus => lhs - rhs,
                _ => unreachable!(),
            };
        }
        Some(lhs)
    }

    fn parse_term(&mut self) -> Option<f32> {
        let mut lhs = self.parse_factor()?;
        while matches!(self.peek().kind, TokenKind::Star | TokenKind::Slash) {
            let op = self.advance();
            let rhs = self.parse_factor()?;
            if op.kind == TokenKind::Slash {
                if rhs.abs() < 1e-12 {
                    self.errors.push(Diagnostic::error(
                        "DSL004",
                        "division by zero in expression",
                        op.span,
                    ));
                    return Some(0.0);
                }
                lhs /= rhs;
            } else {
                lhs *= rhs;
            }
        }
        Some(lhs)
    }

    fn parse_factor(&mut self) -> Option<f32> {
        if self.expr_depth >= MAX_EXPR_DEPTH {
            let t = self.peek().clone();
            self.errors.push(Diagnostic::error(
                "DSL006",
                format!("expression nesting exceeds maximum depth of {MAX_EXPR_DEPTH}"),
                t.span,
            ));
            return None;
        }
        self.expr_depth += 1;
        let result = self.parse_factor_inner();
        self.expr_depth -= 1;
        result
    }

    fn parse_factor_inner(&mut self) -> Option<f32> {
        let t = self.peek().clone();
        match t.kind {
            TokenKind::Plus => {
                self.advance();
                self.parse_factor()
            }
            TokenKind::Minus => {
                self.advance();
                self.parse_factor().map(|v| -v)
            }
            TokenKind::Number => {
                self.advance();
                Some(t.text.parse().unwrap_or(0.0))
            }
            TokenKind::LParen => {
                self.advance();
                let val = self.parse_expr()?;
                if self.peek().kind == TokenKind::RParen {
                    self.advance();
                } else {
                    self.errors.push(Diagnostic::error(
                        "DSL002",
                        "expected ')'",
                        self.peek().span,
                    ));
                }
                Some(val)
            }
            TokenKind::Ident => {
                self.advance();
                match self.vars.get(&t.text) {
                    Some(Value::Number(n)) => Some(*n),
                    _ => {
                        self.errors.push(Diagnostic::error(
                            "DSL004",
                            format!("undefined numeric variable '{}'", t.text),
                            t.span,
                        ));
                        None
                    }
                }
            }
            _ => {
                self.errors.push(Diagnostic::error(
                    "DSL004",
                    format!("expected numeric expression, found '{}'", t.text),
                    t.span,
                ));
                None
            }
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
                    format!("unknown key '{}' in '{}'", entry.key, stmt.kind.keyword()),
                    entry.span,
                )
                .with_hint(hint),
            );
        }
    }
    if !matches!(
        stmt.kind,
        StatementKind::Instance | StatementKind::Animate | StatementKind::Play
    ) {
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

/// Generates a compact (<900-token) live DSL + CLI specification from the parser's allowed tables.
pub fn dsl_spec_text() -> String {
    use std::fmt::Write as _;
    let mut out = String::from(
        "# Umbra DSL Spec (Y-up, meters, degrees RHS, `;` terminates every entry)\n\
         Statements & live allowed keys:\n",
    );
    for &kind in StatementKind::ALL {
        let keys = kind.allowed_keys();
        if keys.is_empty() {
            let _ = writeln!(out, "- {} \"title\" {{ ... }}", kind.keyword());
        } else if kind == StatementKind::Import {
            let _ = writeln!(out, "- import \"<path>\" as <alias>;");
        } else if kind.requires_name() {
            let _ = writeln!(out, "- {} <name> {{ {} }}", kind.keyword(), keys.join(" "));
        } else {
            let _ = writeln!(out, "- {} {{ {} }}", kind.keyword(), keys.join(" "));
        }
    }
    out.push_str(
        "Vars/Math: let w = 1.5; pos [w*0.5, (w+0.2)/2, -0.5];\n\
         Shapes (`mesh`): plane W [D] | box W H D | sphere R | cylinder R H | cone R H | torus R r | disk R | cyclorama W [H] [R]\n\
         extrude H [x0,z0,...] | lathe SEGS [r0,y0,...] [DEG] | tube R [SEGS] [x0,y0,z0,...] | sdf [RES] sphere|box|capsule|torus ... (smooth_union|smooth_sub|union|sub|intersect)\n\
         Part ops (in order): pos [x,y,z]; rot [rx,ry,rz]; scale s|[sx,sy,sz]; physics dynamic|static;\n\
         ground true|y; on \"earlier_part.top|bottom|left|right|front|back|center\" [gap];\n\
         subdiv 1..3; bevel w; taper k; bend deg; array N [dx,dy,dz]; radial_array N deg [ax,ay,az] ([ox,oy,oz]); mirror [nx,ny,nz];\n\
         union|subtract|intersect \"earlier\"; weld [eps]; repair true; manifold true|false; visible false;\n\
         skeleton <skel>; skin auto; morph <name> [dx,dy,dz] ([cx,cy,cz] r | squash);\n\
         Skeleton: bone <n> <parent|none> [p] [r]; ik <name> <u_b> <l_b> <e_b> ([pole]);\n\
         Animate <target>: interpolation linear|step|ease_in|ease_out|smooth|bounce; pos|rot|scale|target|fov|power|color|base|emission|emission_strength|roughness|metallic|opacity;\n\
         Lights: type area|directional|point; shape rect [w,h] | disk r | sphere r; direction [x,y,z]; angle deg; power W; track <node>;\n\
         Environment: ground_fade true|dist; sky true|false; sun_direction [x,y,z]; fog_density d;\n\
         Audio: type clip|synth; path \"rel.wav\"; synth boom|whoosh|chime|pad|kick|click; frame F | beat B;\n\
         Overlay: type title|subtitle|fade|bars; text \"...\"; start_frame A | start_beat B; end_frame C; align top|center|bottom;\n\
         Nodes: node base|emission|roughness|metallic|bump checker|noise|marble|voronoi|ramp|fresnel ...; clearcoat 0..1; hdri \"f.exr\";\n\
         Imports: import \"rel.glb|gltf|obj|stl|usda|usdc|ply|fbx|abc\" as <alias>; instance <alias> { pos ...; };\n\
         Character: character \"robot\" { height leg arm shoulder_width hip_width pos rot } biped joints root hips spine chest neck head shoulder/elbow/wrist_l/r hip/knee/ankle_l/r; attach \"<character>.<joint>\" on part/group;\n\
         Play: play \"robot\" { clip idle|walk|wave|point|lift|look_at; from F; to F; speed amplitude crossfade move [dx,dy,dz] yaw pitch };\n\
         Assets: use robot|alien|star|tree|cottage|lamp|rock|signpost|set_day|set_night as <name> { pos [x,y,z]; rot yaw; scale s; color [r,g,b]; } (characters: play \"<name>\" clips);\n\
         Movie file (.movie): movie \"T\" { fps 12; quality preview|draft|final; seed_mode temporal|stable; width 480; height 270; samples 8; shot \"s\" { scene \"s.umbra\"; frames 0..59; camera \"wide\"; dialogue \"Hero\" at 1.0 for 2.5 \"Hi!\"; } } -> umbra movie file.movie -o out.mp4;\n\
         CLI/MCP: umbra spec | check|render|export|pack|batch FILE [--json --quality preview|draft|final --seed-mode temporal|stable --preview --strict --exposure EV --shutter 0..1 --fps N --frames A:B --storyboard N --backend cpu|gpu|raster|gpu-raster --denoise --neural --upscale 1|2] [-o out.png|out.mp4|mix.wav] | mcp | worker | movie FILE -o out.mp4\n",
    );
    out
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
    fn scene_level_typo_is_not_silent() {
        let err = parse("scene \"t\" { widht 640; }").unwrap_err();
        assert_eq!(err[0].code, "DSL002");
        assert!(err[0].message.contains("widht"), "{err:?}");
        assert!(
            err[0].hint.as_deref().unwrap_or("").contains("width"),
            "{err:?}"
        );
        // Known key in wrong block is also rejected, not discarded.
        let err = parse("scene \"t\" { width 640; }").unwrap_err();
        assert_eq!(err[0].code, "DSL002");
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

    #[test]
    fn dsl_spec_matches_live_allowed_keys_and_token_budget() {
        let spec = dsl_spec_text();
        for &kind in StatementKind::ALL {
            assert!(
                spec.contains(kind.keyword()),
                "spec missing statement {}",
                kind.keyword()
            );
            for key in kind.allowed_keys() {
                assert!(
                    spec.contains(key),
                    "spec missing key '{key}' of '{}'",
                    kind.keyword()
                );
            }
        }
        let words = spec.split_whitespace().count();
        assert!(
            words < 650,
            "spec grew too large for compact LLM context: {words} whitespace tokens"
        );
    }

    #[test]
    fn let_variables_and_arithmetic_expressions_work() {
        let src = r#"
            let base_w = 2.0;
            let gap = 0.25;
            scene "ExprTest" {
                let half = base_w * 0.5;
                let offset = [half + gap, (1.0 + 3.0) / 2.0, -half];
                camera main { pos [0, 2, 5]; target [0, 1, 0]; fov 40 + 5; exposure -0.5; }
                part "block" {
                    mesh box base_w half+0.5 1.0;
                    pos offset;
                }
            }
        "#;
        let doc = parse(src).unwrap();
        let cam = &doc.statements[0];
        assert_eq!(cam.entries[2].value.as_number(), Some(45.0));
        assert_eq!(cam.entries[3].value.as_number(), Some(-0.5));
        let part = &doc.statements[1];
        let mesh_args = part.entries[0].value.as_list().unwrap();
        assert_eq!(mesh_args[1].as_number(), Some(2.0));
        assert_eq!(mesh_args[2].as_number(), Some(1.5));
        assert_eq!(part.entries[1].value.as_vec3(), Some([1.25, 2.0, -1.0]));

        let bad_div = r#"
            let z = 0;
            part "x" { mesh box 1/z 1 1; }
        "#;
        let err = parse(bad_div).unwrap_err();
        assert!(err.iter().any(|d| d.code == "DSL004"));
    }

    #[test]
    fn import_in_scene_dot_idents_and_nested_errors_terminate_cleanly() {
        let ok_src = r#"
            scene "SceneImport" {
                import "asset.glb" as hero;
                instance hero { pos [0, 0, 0]; }
                animate arm.upper { rot 0 [0, 0, 0]; rot 1 [0, 0, 45]; }
            }
        "#;
        let doc = parse(ok_src).unwrap();
        assert_eq!(doc.statements.len(), 3);
        assert_eq!(doc.statements[0].kind, StatementKind::Import);
        assert_eq!(doc.statements[2].name.as_deref(), Some("arm.upper"));

        let bad_nested = r#"
            group g {
                import "bad.glb" as x;
                scene "inner" {}
            }
        "#;
        let err = parse(bad_nested).unwrap_err();
        assert!(err.iter().any(|d| d.code == "DSL002"));
    }
}
