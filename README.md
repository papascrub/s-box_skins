# s-box_skins

Skin pictures for the Rust Legacy servers. The servers link to these files by address: do not rename or delete a published picture.

- `new2/tools/`: the Python scripts that paint the skins
- `ui/`: window and logo pictures

## Get only what you need

A full copy is about 1.8 GB. For the scripts alone, less than 1 MB:

```
git clone --depth 1 --filter=blob:none --no-checkout https://github.com/papascrub/s-box_skins
cd s-box_skins
git sparse-checkout set --no-cone '/new2/tools/' '/README.md'
git checkout main
```

More folders: `git sparse-checkout add '/ui/'`. A new picture outside the chosen folders: `git add --sparse <file>`.
Leave out `--no-checkout` and everything is downloaded after all.
