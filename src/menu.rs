//! The entries of a menu as data: what a program or the shell puts in a context menu. The shell draws them
//! (`memrium_de::menu`), Files hands them to `chebrium::popmenu`; building a list needs neither.

#[derive(Clone, Debug, Default)]
pub struct MenuItem {
    /// returned when clicked; 0 for separators and submenu parents
    pub id: u32,
    pub label: String,
    pub icon: Option<&'static str>,
    pub shortcut: String,
    pub enabled: bool,
    pub checked: bool,
    /// a destructive entry: the highlight turns red over it
    pub danger: bool,
    pub separator: bool,
    pub sub: Vec<MenuItem>,
    /// where a program's icon for the entry comes from, until the shell has made a picture of it (see `cell`)
    pub icon_src: Option<IconSrc>,
    /// the entry's picture in the app-icon atlas
    pub cell: Option<u32>,
}

/// An icon a program asked for: a name in the icon theme, or the PNG it sent.
#[derive(Clone, Debug, PartialEq)]
pub enum IconSrc {
    Name(String),
    Png(Vec<u8>),
}

impl MenuItem {
    pub fn new(id: u32, label: impl Into<String>) -> Self {
        MenuItem { id, label: label.into(), enabled: true, ..Default::default() }
    }

    pub fn sep() -> Self {
        MenuItem { separator: true, enabled: false, ..Default::default() }
    }

    pub fn icon(mut self, name: &'static str) -> Self {
        self.icon = Some(name);
        self
    }

    pub fn key(mut self, s: &str) -> Self {
        self.shortcut = s.into();
        self
    }

    pub fn enabled(mut self, on: bool) -> Self {
        self.enabled = on;
        self
    }

    pub fn checked(mut self, on: bool) -> Self {
        self.checked = on;
        self
    }

    pub fn danger(mut self) -> Self {
        self.danger = true;
        self
    }

    pub fn sub(mut self, items: Vec<MenuItem>) -> Self {
        self.sub = items;
        self
    }
}
