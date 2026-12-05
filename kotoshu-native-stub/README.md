# kotoshu-native (retired)

The native engine ships inside the **`kotoshu`** package since its first
release from [kotoshu-rs](https://github.com/kotoshu/kotoshu-rs). Install
that instead:

```bash
pip install kotoshu
```

`import kotoshu_native` keeps working (the package provides the name);
new code should `import kotoshu` and use `kotoshu.native`. This stub exists
only so that an existing `pip install kotoshu-native` resolves to the real
package. No further releases will be made under this name.
