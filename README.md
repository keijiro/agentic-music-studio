# Agentic Music Studio

コーディングエージェントが Python で書いた譜面を、演奏、歌唱、ミックスして音源に書き出すパッケージです。
楽器の発音には [SpessaSynth Core](https://github.com/spessasus/spessasynth_core) の GS モードと
[GeneralUser GS](https://www.schristiancollins.com/generaluser) 2.0.3 または [SGM V2.01](https://archive.org/details/SGM-V2.01) を、歌声には [VOICEVOX CORE](https://github.com/VOICEVOX/voicevox_core) を使います。
SoundFont にない音は、Python で書いたシンセサイザーや、[Surge XT](https://surge-synthesizer.github.io/) の音色で鳴らせます。

曲はこのリポジトリには置かず、曲ごとのプロジェクトからこのパッケージを参照します。

## 曲のプロジェクト

```
my-song/
├── pyproject.toml
└── songs/
    └── my_song/
        ├── song.py      # タイトル、クレジット、目標ラウドネス、セクションの順序
        └── track.py     # make() が Section を返す
```

`pyproject.toml` の依存に `agentic-music-studio` を加え、`[tool.uv.sources]` で git リポジトリのコミットかタグを指定します。
版を固定しておくと、エンジンを更新しても過去の曲に影響しません。

```toml
[project]
name = "my-song"
version = "0.1.0"
requires-python = ">=3.13"
dependencies = ["agentic-music-studio"]

[tool.uv.sources]
agentic-music-studio = { git = "https://github.com/keijiro/agentic-music-studio", rev = "<コミットかタグ>" }
```

```python
# songs/my_song/song.py
NAME = "my-song"            # 出力ファイル名
TITLE = "My Song"
ARTIST = "..."
COMMENT = "..."
LOUDNESS = -14              # マスターの目標 LUFS
SECTIONS = ["track"]        # 同じフォルダのモジュール名
```

```python
# songs/my_song/track.py
from studio.score import Section


def make():
    s = Section("track", bars=2, tempo=120, chart="C | F")
    s.part("piano", (0, 0)).mel(1, "C5:1 E5 G5:2 | F5:2 C5")
    return s
```

`song.py` では、ほかに `CEILING`、`OFFVOCAL`、`VOCAL`（歌声のクレジット）、`SKIP` を指定できます。
MP3 のコメントには、その版で実際に鳴っている VOICEVOX の歌手のうち、`COMMENT` と `VOCAL` に書かれていないものが自動で加わります。
オフボーカル版に残る声のサンプルも対象です。ビルドの最後に、版ごとのコメントが表示されます。
記譜の書式は `src/studio/score.py` の先頭にあります。音色は 0 始まりの `(バンク, プログラム)` で指定し、ドラムは `(128, キット)` と `drum=True` を使います。

SoundFont は GeneralUser GS (`"gugs"`) が既定です。`font="sgm"` で SGM V2.01 に切り替えられます。`Section` に書くとそのセクションの既定になり、
パートに書いた指定が優先されます。使い分けの基準は [skill の資料](skills/agentic-music-compose/references/soundfonts.md)にあります。

```python
s = Section("track", bars=2, tempo=120, font="sgm")
s.part("piano", (0, 0))                     # SGM
s.part("ukulele", (8, 24), font="gugs")     # GeneralUser GS にしかない音色
```

伴奏は `Section(chart=...)` の和音から作れます。`src/studio/patterns.py` に、和音の刻み、ベースライン、アルペジオ、ドラムなどの関数があります。

```python
chords(s.part("ep", (0, 4)), 1, ["X--x--x-........", "..x---x-x-x-...."])
bassline(s.part("bass", (0, 33)), 1, ["R--r..8-R--5..a-", "R--r..8-R---...."])
```

パートに `synth=` で関数を渡すと、SoundFont の代わりにその関数が演奏します。スーパーソウ、808、ドラム、ライザーなど 14 種の楽器と、VOICEVOX の声を
刻んで鳴らすサンプラーを `src/studio/instruments.py` に用意しています。自作するときに使うオシレーターやフィルターなどの部品は `src/studio/synth.py` にあり、
書き方は先頭の説明と [skill の資料](skills/agentic-music-compose/references/synthesis.md)にまとめています。

歌のパートに `mix["tune"] = delivery()` を指定すると、VOICEVOX の音程と、短い母音や歌い出しの長さを整えます。
ビブラートやしゃくりなどの歌い方は引数で変えられます。説明は `src/studio/tuning.py` にあります。
`mix["mouth"] = 2` のように半音単位で指定すると、音程と長さはそのままで声が若くなります。負の値では大人びた声になります。

パートの `pump=(0.5, 0.5)` はキックに合わせて音量を滑らかに揺らし、`hole=0.3` は主旋律（`mix["lead"]` を付けたパート）が鳴っている間だけ
中央の中域を下げて場所を空けます。

`part.fade((0, -12), (16, 0))` は拍と dB で音量を動かし、`section.stop(30, 32, keep=("vocal",))` は 2 つの拍の間、指定したパート以外を無音にします。

### Surge XT の音色

`studio.surge` を使うと、Surge XT の約 3,500 個の音色をパートに割り当てられます (別途[セットアップ](#セットアップ)が必要です)。

```python
from studio.surge import surge

s.part("bass", (0, 38), level=-9, rev=0,
       synth=surge("Basses/Squared", octave=1, fx="inserts",                  # 1 オクターブ上げ、内蔵のリバーブなどを外す
                   set={"a.filter1.resonance": 0.4},
                   move={"a.filter1.cutoff": [(0, -10), (16, 40)]}))          # [(拍, 値), ...]
```

テンポに同期する LFO やディレイは曲のテンポに従い、同じ譜面からはいつも同じ音ができます。Surge XT で保存した `.fxp` も `Path` で渡せます。
書いた音より 1〜2 オクターブ低く鳴る音色が多いので、`octave` で補ってください。引数の説明は `src/studio/surge.py` の先頭にあります。

音色は名前と、実際に鳴らして測った音程、アタック、明るさ、余韻などで探せます。最初の検索では、全部の音色を 1 分ほどかけて測ります。

```sh
uv run python -m studio.surge bass pitch=-12 attack=..10 tail=..0.3 sort=bright
```

条件の一覧は、`uv run python -m studio.surge` で表示されます。

## コマンド

曲のプロジェクトの中で実行します。`pyproject.toml` と `songs/` のあるフォルダを、現在のフォルダから上に向かって探します。

```sh
uv run python -m studio.build songs/my_song            # dist/ に WAV、MP3、MIDI を書き出す
uv run python -m studio.build songs/my_song --check    # 譜面の検査、旋律の統計、ピアノロールのみ
uv run python -m studio.ab songs/my_song               # 前の版と今の版を、音量を揃えて交互に並べる
uv run python -m studio.audition songs/my_song         # 使用する音色の音程とアタックを測る
uv run python -m studio.prune                          # 使われなくなったキャッシュを一覧にする（--delete で削除）
uv run python -m studio.sf2 guitar                     # 音色を名前で探す
uv run python -m studio.sf2 sgm guitar                 # SGM の音色を名前で探す
uv run python -m studio.surge pluck attack=..10        # Surge XT の音色を、名前と音の特徴で探す
uv run python -m studio.surge "Basses/Squared" filter  # その音色のパラメーターを、名前で絞って表示する
```

ビルドで音が変わると、置き換わる前のマスターが `build/<曲>/previous/` に残ります。`studio.ab` はそれと `dist/` を比べ、違いの大きい所を選んで
`build/<曲>/ab.mp3` に書き出します。`--at サビ1,1:31` で場所を、`--before` で比べる相手の WAV を指定できます。

`build/` にはパート別のステム、シンセサイザーの演奏、VOICEVOX のフレーズ、波形やピアノロールの画像を保存します。
歌声の推論結果は毎回わずかに変わるため、同じテイクを残したい場合は `build/voice/` を保管してください。
ステムと演奏のキャッシュは、譜面を直すたびに増えます。`studio.prune` は今の譜面が使わないものだけを選びます。`build/voice/` と、歌声を含む演奏は対象外です。

## セットアップ

Apple Silicon の macOS 用です。Node.js、uv、FFmpeg (libmp3lame 付き) が必要です。利用するだけなら npm は不要です。

音源は `~/.local/share/agentic-music-studio/` に一度だけ置けば、すべての曲から使えます。置き場所は環境変数 `STUDIO_HOME` で変更できます。
プロジェクトの中に `soundfonts/` の SF2 ファイルや `voicevox/` があれば、そちらを優先します。

1. GeneralUser GS 2.0.3 を `soundfonts/GeneralUser-GS.sf2` として置きます。[ライセンス](soundfonts/GeneralUser-GS-LICENSE.txt)も参照してください。
   SGM を使う場合は、[SGM V2.01](https://archive.org/details/SGM-V2.01) (David Shan、247 MB) も `soundfonts/SGM-V2.01.sf2` として置きます。
   [GitHub で配布されている版](https://github.com/open-soundfonts/SGM_V2_01_soundfonts)は同じ音色を 3 つの SF2 に分けたもので、そのままでは使えません。

```sh
curl -fL --create-dirs -o ~/.local/share/agentic-music-studio/soundfonts/SGM-V2.01.sf2 https://archive.org/download/SGM-V2.01/SGM-V2.01.sf2
shasum -a 256 ~/.local/share/agentic-music-studio/soundfonts/SGM-V2.01.sf2    # 86f2dc4b6983257ce7f983e62afedd22ea35e6e53e3f391360d9f125ce1ea088
```

2. 歌声を使う場合は、[VOICEVOX CORE 0.17.2](https://github.com/VOICEVOX/voicevox_core/releases/tag/0.17.2) の `download-osx-arm64` を使い、利用規約を確認して以下を実行します。

```sh
./download-osx-arm64 --only models onnxruntime dict --models-version 0.17.1 --models-pattern s0.vvm -o ~/.local/share/agentic-music-studio/voicevox
```

歌唱指導用のスタイル 6000 を含む VVM 0.17.1 の `s0.vvm` が必要です。生成した歌声にはクレジットの表記が必要です。

3. Surge XT の音色を使う場合は、リポジトリを clone したフォルダで次を実行します。Xcode、CMake、Ninja が必要です。
   Surge XT 1.4.2 のソースを取得して Python バインディングをビルドし、音色と一緒に `surge/` へ置きます (約 600 MB)。
   アプリ版の Surge XT は不要で、その設定にも影響しません。

```sh
surge/setup.sh
```

## エージェント向けの skill

[skills/agentic-music-compose](skills/agentic-music-compose/SKILL.md) に、制作の手順と、音色やミックス、歌声の扱い方をまとめています。
リポジトリを clone したフォルダで次を実行すると、Claude Code と、`~/.agents/skills` を読むエージェントのどちらからも使えます。

```sh
mkdir -p ~/.claude/skills ~/.agents/skills
ln -s "$PWD/skills/agentic-music-compose" ~/.claude/skills/
ln -s "$PWD/skills/agentic-music-compose" ~/.agents/skills/
```

## 開発

```sh
uv sync
uv run python -m unittest discover -s tests -v     # GeneralUser GS が必要。SGM や Surge XT がなければ、その音のテストは省かれる
```

`src/studio/spessa.mjs` は `renderer/spessa.mjs` と依存パッケージを 1 ファイルにまとめた生成物です。
`renderer/` か依存を変えたら、作り直して一緒にコミットします。内容が変わると、曲側のステムのキャッシュも作り直されます。

```sh
npm ci --ignore-scripts
npm run build
```

Surge XT への変更は `surge/surgepy.patch` にあります。パッチを変えたら、`surge/setup.sh` と `src/studio/surge.py` の `VERSION` の末尾を上げます。
版ごとに別のフォルダへ入るので、古い版に固定した曲もそのまま鳴ります。

## ライセンス

[Unlicense](LICENSE) です。ただし、次のものにはそれぞれのライセンスが適用されます。

- `src/studio/spessa.mjs` に同梱した SpessaSynth Core、stb-vorbis (Apache-2.0)、fflate (MIT)。[ライセンス全文](src/studio/spessa.LICENSES.txt)
- `surge/surgepy.patch`。Surge XT のソースコードの一部を含み、GPL-3.0-or-later です。
- 別途ビルドする Surge XT (GPL-3.0-or-later)。別のプロセスとして動かし、このリポジトリには含みません。[公式の FAQ](https://surge-synthesizer.github.io/faq) によると、作った曲の利用に制限はありません。
- 別途入手する GeneralUser GS、SGM V2.01、VOICEVOX。VOICEVOX の歌声を公開するときは、クレジットの表記が必要です。
