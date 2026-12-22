<p align="center">
  <img src="icon.png" width="128" height="128" alt="memrium-core, light icon">
  &nbsp;&nbsp;
  <img src="icon-dark.png" width="128" height="128" alt="memrium-core, dark icon">
</p>

# memrium-core

What [Memrium](https://github.com/Supchik22/memrium-desktop) programs share with the shell, without the shell: a program
that needs it links this crate, not the compositor's library.

| module | what it gives |
|---|---|
| `apps`, `apprules`, `appscope`, `softapps` | installed applications (`.desktop`, icon themes) and launching them with the desktop's rules |
| `mimeapps`, `fsops`, `recent`, `files` | file types and their programs (Open With), file operations, trash, recent files, the file manager's preferences |
| `thumbs`, `thumbcache`, `video` | thumbnails (the shared freedesktop cache), video frames (document, font and 3D previews moved to `memrium-quicklook`) |
| `archive` | reading and writing zip, tar, 7z and compressed files |
| `menu` | menu entries as data |
| `icondoc`, `iconrender` | the library of icon documents and the icon themes made of it |
| `sommerso-engine/` | a crate of its own: the engine of [Sommerso](https://github.com/Supchik22/sommerso), documents of layers with glass, vectors and 3D objects, read, drawn and written without a window |
| `cutout`, `ocr`, `semsearch` | the object cut-out, text recognition and search by meaning (tract, or onnxruntime when installed) |
| `gpu`, `sysmon` | the graphics cards and the machine's load |
| `wallpapers` | the wallpapers on the machine |

Built on [Chebrium](https://github.com/Supchik22/chebrium). The rule it follows (programs stand alone and meet only
through contracts) is in the desktop's `docs/ARCHITECTURE.md`.
