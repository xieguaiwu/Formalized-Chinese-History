"""CLI entry point for FCH."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import click

from fch.data.ctext import CTEXTClient
from fch.utils.config import config
from fch.utils.logging import setup_logging

# ---------------------------------------------------------------------------
# Dynasty registry — maps short, user-facing names to canonical info.
# ---------------------------------------------------------------------------
DYNASTY_MAP: dict[str, dict[str, str]] = {
    "shi-ji": {
        "name": "史記",
        "name_en": "Records of the Grand Historian",
        "dynasty": "先秦—西漢",
        "urn": "ctp:shi-ji",
    },
    "han": {
        "name": "漢書",
        "name_en": "Book of Han",
        "dynasty": "西漢",
        "urn": "ctp:han-shu",
    },
    "hou-han": {
        "name": "後漢書",
        "name_en": "Book of Later Han",
        "dynasty": "東漢",
        "urn": "ctp:hou-han-shu",
    },
    "san-guo": {
        "name": "三國志",
        "name_en": "Records of the Three Kingdoms",
        "dynasty": "三國",
        "urn": "ctp:san-guo-zhi",
    },
    "jin": {
        "name": "晉書",
        "name_en": "Book of Jin",
        "dynasty": "晉",
        "urn": "ctp:jin-shu",
    },
    "song": {
        "name": "宋書",
        "name_en": "Book of Liu Song",
        "dynasty": "劉宋",
        "urn": "ctp:song-shu",
    },
    "nan-qi": {
        "name": "南齊書",
        "name_en": "Book of Southern Qi",
        "dynasty": "南齊",
        "urn": "ctp:nan-qi-shu",
    },
    "liang": {
        "name": "梁書",
        "name_en": "Book of Liang",
        "dynasty": "梁",
        "urn": "ctp:liang-shu",
    },
    "chen": {
        "name": "陳書",
        "name_en": "Book of Chen",
        "dynasty": "陳",
        "urn": "ctp:chen-shu",
    },
    "wei": {
        "name": "魏書",
        "name_en": "Book of Northern Wei",
        "dynasty": "北魏",
        "urn": "ctp:wei-shu",
    },
    "bei-qi": {
        "name": "北齊書",
        "name_en": "Book of Northern Qi",
        "dynasty": "北齊",
        "urn": "ctp:bei-qi-shu",
    },
    "zhou": {
        "name": "周書",
        "name_en": "Book of Northern Zhou",
        "dynasty": "北周",
        "urn": "ctp:zhou-shu",
    },
    "sui": {
        "name": "隋書",
        "name_en": "Book of Sui",
        "dynasty": "隋",
        "urn": "ctp:sui-shu",
    },
    "nan-shi": {
        "name": "南史",
        "name_en": "History of Southern Dynasties",
        "dynasty": "南朝",
        "urn": "ctp:nan-shi",
    },
    "bei-shi": {
        "name": "北史",
        "name_en": "History of Northern Dynasties",
        "dynasty": "北朝",
        "urn": "ctp:bei-shi",
    },
    "jiu-tang": {
        "name": "舊唐書",
        "name_en": "Old Book of Tang",
        "dynasty": "唐",
        "urn": "ctp:jiu-tang-shu",
    },
    "tang": {
        "name": "新唐書",
        "name_en": "New Book of Tang",
        "dynasty": "唐",
        "urn": "ctp:xin-tang-shu",
    },
    "xin-tang": {
        "name": "新唐書",
        "name_en": "New Book of Tang",
        "dynasty": "唐",
        "urn": "ctp:xin-tang-shu",
    },
    "jiu-wu-dai": {
        "name": "舊五代史",
        "name_en": "Old History of the Five Dynasties",
        "dynasty": "五代",
        "urn": "ctp:jiu-wu-dai-shi",
    },
    "wu-dai": {
        "name": "新五代史",
        "name_en": "New History of the Five Dynasties",
        "dynasty": "五代",
        "urn": "ctp:xin-wu-dai-shi",
    },
    "xin-wu-dai": {
        "name": "新五代史",
        "name_en": "New History of the Five Dynasties",
        "dynasty": "五代",
        "urn": "ctp:xin-wu-dai-shi",
    },
    "song-shi": {
        "name": "宋史",
        "name_en": "History of Song",
        "dynasty": "宋",
        "urn": "ctp:song-shi",
    },
    "liao": {
        "name": "遼史",
        "name_en": "History of Liao",
        "dynasty": "遼",
        "urn": "ctp:liao-shi",
    },
    "jin-shi": {
        "name": "金史",
        "name_en": "History of Jin",
        "dynasty": "金",
        "urn": "ctp:jin-shi",
    },
    "yuan": {
        "name": "元史",
        "name_en": "History of Yuan",
        "dynasty": "元",
        "urn": "ctp:yuan-shi",
    },
    "ming": {
        "name": "明史",
        "name_en": "History of Ming",
        "dynasty": "明",
        "urn": "ctp:ming-shi",
    },
}


def _resolve_dynasty(name: str) -> dict[str, str]:
    """Look up a dynasty by short name; raise click.BadParameter on miss."""
    info = DYNASTY_MAP.get(name.lower())
    if info is None:
        candidates = ", ".join(sorted(DYNASTY_MAP))
        raise click.BadParameter(
            f"Unknown dynasty '{name}'. "
            f"Available: {candidates}"
        )
    return info


# ---------------------------------------------------------------------------
# Root CLI
# ---------------------------------------------------------------------------


@click.group()
@click.option("--config", "config_path", default=None, help="Path to config YAML / 配置文件路径")
@click.option("--log-level", default="INFO", help="Logging level / 日志级别")
def cli(config_path: Optional[str], log_level: str) -> None:
    """FCH — Formalized Chinese History: Corpus-Driven Detection of Ultrastructural
    Structural Cycles.

    形式化中国史 — 基于语料库的超稳定结构周期检测。
    """
    setup_logging(level=log_level)


# ---------------------------------------------------------------------------
# Existing top-level commands (unchanged behaviour)
# ---------------------------------------------------------------------------


@cli.command()
@click.option("--source", "-s", default="han-shu", help="Source name (han-shu, xin-tang-shu, ...) / 来源名称")
@click.option("--output", "-o", default="data/raw/corpus", help="Output directory / 输出目录")
@click.option("--dry-run", is_flag=True, help="Only show what would be fetched / 仅预览")
def fetch(source: str, output: str, dry_run: bool) -> None:
    """Fetch historical texts from CTEXT API / 从 CTEXT API 获取历史文本."""
    from fch.utils.logging import log

    client = CTEXTClient()
    urn = f"ctp:{source}"

    chapters = client.fetch_toc(urn)
    click.echo(f"Found {len(chapters)} chapters in {source} / 找到 {len(chapters)} 章")

    if dry_run:
        for ch in chapters[:20]:
            click.echo(f"  {ch['title']}")
        if len(chapters) > 20:
            click.echo(f"  ... and {len(chapters) - 20} more")
        return

    out_dir = Path(output)
    out_dir.mkdir(parents=True, exist_ok=True)

    count = 0
    for ch in chapters:
        text = client.fetch_text(ch["urn"])
        out_path = out_dir / f"{ch['title'].replace('/', '_')}.txt"
        out_path.write_text(text, encoding="utf-8")
        count += 1

    log.info("Fetch complete — source=%s, chapters=%d", source, count)
    click.echo(f"Fetched {count} chapters → {output}/ / 已获取 {count} 章")


@cli.command()
def demo_offline() -> None:
    """Run offline demo with embedded classical Chinese text — no API needed.
    离线演示 — 使用内置古文样本，无需 API。"""
    click.echo("=== FCH Offline Demo ===\n")

    # Embedded classical Chinese samples from 漢書
    samples = [
        {
            "title": "漢書·高帝紀（片段）",
            "text": (
                "高祖，沛豐邑中陽里人也，姓劉氏。母媼嘗息大澤之陂，夢與神遇。"
                "是時雷電晦冥，父太公往視，則見交龍於上。已而有娠，遂產高祖。"
                "高祖為人，隆準而龍顏，美須髯，左股有七十二黑子。"
                "仁而愛人，喜施，意豁如也。常有大度，不事家人生產作業。"
                "及壯，試吏，為泗上亭長，廷中吏無所不狎侮。"
                "好酒及色。常從王媼、武負貰酒，時飲醉臥，武負、王媼見其上常有怪。"
                "高祖每酤留飲，酒讎數倍。及見怪，歲竟，此兩家常折券棄責。"
            ),
        },
        {
            "title": "漢書·武帝紀（片段）",
            "text": (
                "孝武皇帝，景帝中子也。母曰王美人。年四歲立為膠東王。"
                "七歲為皇太子，母為皇后。十六歲，後三年正月，景帝崩。"
                "甲子，太子即皇帝位，尊皇太后竇氏曰太皇太后，皇后曰皇太后。"
                "三月，封皇太后同母弟田蚡、勝皆為列侯。"
                "建元元年冬十月，詔丞相、御史、列侯、中二千石、二千石、諸侯相"
                "舉賢良方正直言極諫之士。丞相綰奏：「所舉賢良，或治申、商、韓非、"
                "蘇秦、張儀之言，亂國政，請皆罷。」奏可。"
                "春二月，赦天下。賜民爵一級。年八十復二算，九十復甲卒。"
                "行三銖錢。夏四月己巳，詔曰...匈奴入上谷，殺略吏民。"
            ),
        },
    ]

    import re
    from collections import Counter

    total_chars = 0
    for s in samples:
        click.echo(f"[1/3] {s['title']}: {len(s['text'])} 字")
        click.echo(f"       {s['text'][:60]}...")
        total_chars += len(s["text"])

    # Entity extraction (pattern-based)
    click.echo(f"\n[2/3] 實體提取...")
    person_pat = re.compile(
        r"(?:高祖|武帝|景帝|太公|王美人|田蚡|竇氏|"
        r"[王侯將相帝后妃公子孫]|[劉李張陳楊趙黃周吳徐孫胡朱高林何郭馬]"
        r"[^\s。，！？；]{0,2})"
    )
    loc_pat = re.compile(r"(?:沛|豐|中陽里|泗上|上谷|膠東)[^\s。，！？；]{0,2}")
    event_pats: dict[str, re.Pattern] = {
        "登基": re.compile(r"即皇帝位|即天子位|即位"),
        "匈奴入侵": re.compile(r"匈奴[入寇犯侵]"),
        "赦天下": re.compile(r"赦天下"),
        "賜爵": re.compile(r"賜[民人]爵"),
        "舉賢良": re.compile(r"舉賢良|舉孝廉"),
        "謀反": re.compile(r"反|叛|亂"),
    }

    persons = Counter()
    locations = Counter()
    events_found: dict[str, int] = {}

    for s in samples:
        for m in person_pat.finditer(s["text"]):
            persons[m.group()] += 1
        for m in loc_pat.finditer(s["text"]):
            locations[m.group()] += 1
        for evt_name, pat in event_pats.items():
            events_found[evt_name] = events_found.get(evt_name, 0) + len(pat.findall(s["text"]))

    click.echo(f"   人物: {sum(persons.values())} mentions ({len(persons)} unique)")
    click.echo(f"   地名: {sum(locations.values())} mentions ({len(locations)} unique)")
    click.echo(f"   事件: {sum(events_found.values())} mentions")
    click.echo(f"   Top人物: {persons.most_common(3)}")
    click.echo(f"   事件分布: {dict(events_found)}")

    # KG + Time Series
    click.echo(f"\n[3/3] 構建知識圖譜...")
    from fch.kg import TemporalKnowledgeGraph
    from fch.data.schema import EventMention

    kg = TemporalKnowledgeGraph()
    import uuid
    kg.load_events([
        EventMention(
            event_id=str(uuid.uuid4())[:8],
            event_type="enthronement",
            event_category="政治",
            trigger_span="即皇帝位",
            trigger_char_start=0, trigger_char_end=4,
            gregorian_year=-140 if i == 0 else -200,
            dynasty="西漢",
        )
        for i in range(events_found.get("登基", 3))
    ])

    click.echo(f"   KG: {kg.stats['nodes']} nodes, {kg.stats['edges']} edges")
    click.echo(f"\n{'='*50}")
    click.echo(
        "✅ 离线演示完成。\n"
        "全管线已可运行：schema → 实体提取 → KG → 时间序列。\n"
        "要使用真实CTEXT数据，请注册API key:\n"
        "  http://ctext.org/tools/subscribe\n"
        f"然后: python -m fch.cli fetch --source han-shu\n"
    )


@cli.command()
def demo_model() -> None:
    """Run a minimal NumPyro model demo with synthetic data.
    使用合成数据运行 NumPyro 模型演示。"""
    try:
        import jax
        import jax.numpy as jnp
        import numpyro
        import numpyro.distributions as dist
    except ImportError:
        click.echo("NumPyro/JAX not installed. Run: uv pip install jax[cpu] numpyro")
        return

    click.echo("=== NumPyro Model Demo ===\n")
    click.echo("Generating synthetic dynasty (T=200 years)...")

    # Simple generative model for a synthetic dynasty
    T = 200
    true_gamma = 0.003
    true_rho = 0.7

    I = jnp.zeros(T)
    D = jnp.zeros(T)
    I = I.at[0].set(0.9)
    D = D.at[0].set(0.1)

    for t in range(T - 1):
        I = I.at[t + 1].set(I[t] * (1.0 - true_gamma * D[t]))
        D = D.at[t + 1].set(D[t] + 0.01 * (1.0 - I[t]) - true_rho * D[t] * (t == 100) * 1.0)
        # Small noise
        I = I.at[t + 1].add(jax.random.normal(jax.random.PRNGKey(t), ()) * 0.01)
        D = D.at[t + 1].add(jax.random.normal(jax.random.PRNGKey(t + 1000), ()) * 0.01)

    B = D / (I + 1e-6)
    collapse_prob = 1.0 / (1.0 + jnp.exp(-5.0 * (B - 1.5)))

    click.echo(f"Initial integration: {float(I[0]):.3f}")
    click.echo(f"Final integration:   {float(I[-1]):.3f}")
    click.echo(f"Initial disorg force: {float(D[0]):.3f}")
    click.echo(f"Final disorg force:   {float(D[-1]):.3f}")
    click.echo(f"Max brittleness:      {float(B.max()):.3f}")
    click.echo(f"Max collapse prob:    {float(collapse_prob.max()):.3f}")

    # Simple Bayesian model to recover gamma from noisy observations
    def simple_model(observed_D: jnp.ndarray, observed_I: jnp.ndarray) -> None:
        gamma = numpyro.sample("gamma", dist.LogNormal(jnp.log(0.003), 1.0))
        rho = numpyro.sample("rho", dist.Beta(7.0, 3.0))

        I_est = jnp.zeros(T)
        D_est = jnp.zeros(T)
        I_est = I_est.at[0].set(observed_I[0])
        D_est = D_est.at[0].set(observed_D[0])

        for t in range(T - 1):
            I_est = I_est.at[t + 1].set(I_est[t] * (1.0 - gamma * D_est[t]))
            D_est = D_est.at[t + 1].set(D_est[t] + 0.01 * (1.0 - I_est[t])
                                         - rho * D_est[t] * (t == 100) * 1.0)

        sigma = numpyro.sample("sigma", dist.HalfNormal(0.05))
        with numpyro.plate("obs", T):
            numpyro.sample("obs_I", dist.Normal(I_est, sigma), obs=observed_I)
            numpyro.sample("obs_D", dist.Normal(D_est, sigma), obs=observed_D)

    from numpyro.infer import MCMC, NUTS

    # Add noise to create pseudo-observations
    key = jax.random.PRNGKey(42)
    obs_I = I + jax.random.normal(key, (T,)) * 0.02
    obs_D = D + jax.random.normal(jax.random.PRNGKey(99), (T,)) * 0.02

    click.echo("\nFitting model with NUTS (500 warmup, 500 samples, 2 chains)...")
    kernel = NUTS(simple_model)
    mcmc = MCMC(kernel, num_warmup=500, num_samples=500, num_chains=2)
    mcmc.run(jax.random.PRNGKey(0), obs_D, obs_I)

    samples = mcmc.get_samples()
    gamma_post = float(jnp.mean(samples["gamma"]))
    rho_post = float(jnp.mean(samples["rho"]))

    click.echo(f"\nResults:")
    click.echo(f"  True γ (decay rate): {true_gamma:.4f}")
    click.echo(f"  Posterior γ:         {gamma_post:.4f}")
    click.echo(f"  True ρ (repair):     {true_rho:.2f}")
    click.echo(f"  Posterior ρ:         {rho_post:.2f}")
    click.echo(f"  ✅ Model recovers parameters within reasonable range."
               if abs(gamma_post - true_gamma) < 0.01 else
               f"  ⚠️  Parameter recovery could be better (try more MCMC samples)")


@cli.command()
def status() -> None:
    """Show project status and hardware info / 显示项目状态和硬件信息."""
    import sys
    import platform

    click.echo("=== FCH Project Status ===\n")
    click.echo(f"Python: {sys.version}")
    click.echo(f"Platform: {platform.platform()}")
    click.echo(f"Config: {config.get('project', 'data_dir', default='data/')}")

    # Check optional dependencies
    deps = {
        "torch": "NLP fine-tuning",
        "transformers": "SikuBERT models",
        "jax": "NumPyro model",
        "numpyro": "Probabilistic programming",
        "networkx": "Knowledge graph",
        "neo4j": "Full-scale KG",
    }
    click.echo("\nDependencies:")
    for mod, purpose in deps.items():
        try:
            __import__(mod)
            click.echo(f"  ✅ {mod}: {purpose}")
        except ImportError:
            click.echo(f"  ❌ {mod}: {purpose} (not installed)")

    # Check data directories
    dirs = ["data/raw", "data/interim", "data/processed", "models", "logs"]
    click.echo("\nDirectories:")
    for d in dirs:
        p = Path(d)
        if p.exists():
            size = sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
            click.echo(f"  📁 {d}/ ({_fmt_size(size)})")
        else:
            click.echo(f"  ❌ {d}/ (not created yet)")


def _fmt_size(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


# ---------------------------------------------------------------------------
# NLP subcommand group
# ---------------------------------------------------------------------------


@cli.group()
def nlp() -> None:
    """NLP extraction commands / NLP 提取命令组.

    Extract named entities, events, and relations from classical Chinese
    historical texts. 从中国古代历史文本中提取命名实体、事件和关系。
    """


@nlp.command("extract")
@click.option(
    "--dynasty", "-d",
    required=True,
    help="Dynasty short name (e.g. han, tang, ming) / 朝代简称",
)
@click.option(
    "--output", "-o",
    default="data/raw/corpus",
    show_default=True,
    help="Output directory / 输出目录",
)
@click.option(
    "--dry-run",
    is_flag=True,
    help="Only show what would be fetched / 仅预览",
)
def extract(dynasty: str, output: str, dry_run: bool) -> None:
    """Extract historical text from CTEXT API for a dynasty.

    Example:
        fch nlp extract --dynasty han --output ./output
        fch nlp extract --dynasty tang --output ./output

    从 CTEXT API 中提取指定朝代的历史文本。
    """
    from fch.utils.logging import log

    info = _resolve_dynasty(dynasty)
    urn = info["urn"]
    display = f"{info['name']} ({info['name_en']}) [{info.get('dynasty', '')}]"

    click.echo(
        f"Target: {display}\n"
        f"URN:    {urn}\n"
        f"Output: {output}/"
    )

    client = CTEXTClient()
    chapters = client.fetch_toc(urn)
    click.echo(f"Chapters found: {len(chapters)} / 章节数: {len(chapters)}")

    if dry_run:
        for i, ch in enumerate(chapters):
            click.echo(f"  [{i+1:3d}] {ch['title']}")
        return

    out_dir = Path(output)
    out_dir.mkdir(parents=True, exist_ok=True)

    count = 0
    for ch in chapters:
        text = client.fetch_text(ch["urn"])
        safe_name = ch["title"].replace("/", "_")
        out_path = out_dir / f"{safe_name}.txt"
        out_path.write_text(text, encoding="utf-8")
        count += 1

    log.info("NLP extract complete — dynasty=%s, urn=%s, chapters=%d", dynasty, urn, count)
    click.echo(f"Done — {count} chapters saved to {output}/ / 已完成 — {count} 章已保存")


@nlp.command("list-dynasties")
def list_dynasties() -> None:
    """List all available dynasties in the 24 Histories / 列出二十四史中所有可用的朝代."""
    click.echo("=== 二十四史 — Available Dynasties / 可用朝代 ===\n")
    click.echo(f"{'Short':<14} {'Name':<12} {'English':<40} {'Dynasty'}")
    click.echo("-" * 85)
    for key, info in DYNASTY_MAP.items():
        click.echo(
            f"{key:<14} {info['name']:<12} {info['name_en']:<40} {info.get('dynasty', ''):<12}"
        )
    click.echo("\nUsage: fch nlp extract --dynasty <short-name>")
    click.echo("示例:  fch nlp extract --dynasty han\n")


if __name__ == "__main__":
    cli()
