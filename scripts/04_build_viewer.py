"""Step 4: build app/surface_viewer.html, a self-contained interactive page (version 2).

Pick an index and a date: 3D implied-vol surface, smiles at 1/7/30/90 days, ATM term structure, the
30-day implied vs realized history shaded by surface regime, the implied-minus-realized heatmap by month
and tenor (Viz 4), and the excess premium by tenor (final analyses F2). Regimes and the excess premium
come from notebooks/final_analyses.ipynb (data/processed/regimes.parquet, premium_by_tenor.parquet); the
page still builds without them. Only fitted SVI parameters and daily summary numbers are embedded
(no raw quotes). Open the file in a browser; Plotly loads from a CDN.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

Repo_Folder = Path(__file__).resolve().parents[1]
Data_Folder = Repo_Folder / "data" / "processed"
Output_File = Repo_Folder / "app" / "surface_viewer.html"
Short_Name = {"SPXW": "SPX", "NDXP": "NDX"}
Tenor_Edges = [0, 2.5, 7.5, 14.5, 30.5, 60.5, 200]
Tenor_Labels = ["1-2d", "3-7d", "8-14d", "15-30d", "31-60d", "61d+"]
Fit_Columns = ["T", "a", "b", "rho", "m", "s", "k_min", "k_max", "atm_iv"]


def Round_Six(Value):
    """Round to 6 significant digits; missing values become None (null in JSON)."""
    if not np.isfinite(Value):
        return None
    return float(f"{Value:.6g}")


def Round_List(Values):
    """Round_Six applied to every value."""
    Rounded = []
    for Value in Values:
        Rounded.append(Round_Six(Value))
    return Rounded


def Heatmap(Samples: pd.DataFrame, Root: str) -> dict:
    """Mean ATM IV minus realized vol to expiry (vol points) by month priced and tenor, as in Viz 4."""
    Is_Root = Samples["root"] == Root
    Root_Samples = Samples[Is_Root].copy()

    # month, tenor bucket, gap
    Root_Samples["month"] = pd.to_datetime(Root_Samples["date"]).dt.to_period("M").astype(str)
    Root_Samples["tenor"] = pd.cut(Root_Samples["days"], Tenor_Edges, labels=Tenor_Labels)
    Root_Samples["gap"] = (Root_Samples["atm_iv"] - Root_Samples["rv_to_expiry"]) * 100
    Means = Root_Samples.groupby(["tenor", "month"], observed=True)["gap"].mean()
    Months = sorted(Root_Samples["month"].unique())

    # one row per tenor
    Grid = []
    for Tenor in Tenor_Labels:
        Grid_Row = []
        for Month in Months:
            if (Tenor, Month) in Means.index:
                Grid_Row.append(Round_Six(Means[(Tenor, Month)]))
            else:
                Grid_Row.append(None)
        Grid.append(Grid_Row)
    return {"months": Months, "tenors": Tenor_Labels, "z": Grid}


def Fits_By_Date(Fits: pd.DataFrame) -> dict:
    """{date text: list of rounded fit rows} for one root."""
    By_Date = {}
    for Trade_Date, Day_Fits in Fits.groupby("date", sort=True):
        Rows = []
        for Fit_Row in Day_Fits[Fit_Columns].to_numpy(float):
            Rows.append(Round_List(Fit_Row))
        By_Date[str(Trade_Date)] = Rows
    return By_Date


def Percent_Above_Fair(Log_Excess_Values):
    """Log excess premium -> implied vol above fair, in %, rounded."""
    Values = []
    for Value in Log_Excess_Values:
        Values.append(Round_Six((np.exp(-Value) - 1) * 100))
    return Values


def Root_Payload(Root, Name, Daily, Samples, Regimes, Premium) -> dict:
    """Everything the page needs for one index."""
    Fits = pd.read_parquet(Data_Folder / f"svi_{Root}.parquet").sort_values(["date", "T"])
    Is_Root = Daily["root"] == Root
    Root_Daily = Daily[Is_Root].set_index("date")
    Fit_Dates = pd.Index(Fits["date"].unique())
    By_Date = Fits_By_Date(Fits)

    Payload = {
        "dates": list(By_Date),
        "fits": By_Date,
        "iv30": Round_List(Root_Daily["iv30"].reindex(Fit_Dates).to_numpy(float)),
        "rv30": Round_List(Root_Daily["rv30_fwd"].reindex(Fit_Dates).to_numpy(float)),
        "skew30": Round_List(Root_Daily["skew30"].reindex(Fit_Dates).to_numpy(float)),
        "heat": Heatmap(Samples, Root),
    }

    # regime name per date
    if Regimes is not None:
        Is_Root = Regimes["root"] == Root
        Regime_Of = Regimes[Is_Root].set_index("date")["regime_name"]
        Regime_List = []
        for Trade_Date in Fits["date"].unique():
            Regime_List.append(Regime_Of.get(Trade_Date))
        Payload["regime"] = Regime_List

    # excess premium chart
    if Premium is not None:
        Is_Index = Premium["index"] == Name
        Root_Premium = Premium[Is_Index]
        Payload["prem"] = {
            "tenor": Root_Premium["tenor"].tolist(),
            "mid": Percent_Above_Fair(Root_Premium["excess premium"]),
            "lo": Percent_Above_Fair(Root_Premium["CI high"]),
            "hi": Percent_Above_Fair(Root_Premium["CI low"]),
        }
    return Payload


def Load_If_Present(File_Path: Path):
    """Read a parquet file, or None if it is not there."""
    if File_Path.exists():
        return pd.read_parquet(File_Path)
    return None


def Make_Payload() -> dict:
    """Data for both indexes."""
    Daily = pd.read_parquet(Data_Folder / "daily.parquet")
    Samples = pd.read_parquet(Data_Folder / "samples.parquet")
    Regimes = Load_If_Present(Data_Folder / "regimes.parquet")
    Premium = Load_If_Present(Data_Folder / "premium_by_tenor.parquet")

    Payload = {}
    for Root in Short_Name:
        Name = Short_Name[Root]
        Payload[Name] = Root_Payload(Root, Name, Daily, Samples, Regimes, Premium)
    return Payload


Page_Html = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Volatility Surface Viewer</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/plotly.js/2.35.2/plotly.min.js"></script>
<style>
:root{--bg:#fcfcfb;--panel:#ffffff;--ink:#0b0b0b;--muted:#52514e;--line:#e6e5e1;--s1:#2a78d6;--s2:#eb6834;--s3:#1baf7a;--s4:#eda100;--grey:#9a9994}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#1a1a19;--panel:#222220;--ink:#f0efec;--muted:#c3c2b7;--line:#3a3936;--s1:#3987e5;--s2:#d95926;--s3:#199e70;--s4:#c98500;--grey:#8a8984}}
:root[data-theme="dark"]{--bg:#1a1a19;--panel:#222220;--ink:#f0efec;--muted:#c3c2b7;--line:#3a3936;--s1:#3987e5;--s2:#d95926;--s3:#199e70;--s4:#c98500;--grey:#8a8984}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 system-ui,-apple-system,Segoe UI,sans-serif}
header{padding:18px 16px 6px;max-width:1280px;margin:auto}h1{font-size:20px;margin:0 0 4px}header p{margin:0;color:var(--muted)}
.controls{display:flex;flex-wrap:wrap;gap:12px;align-items:center;padding:10px 16px;max-width:1280px;margin:auto}
select,button{font:inherit;color:var(--ink);background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:5px 10px;cursor:pointer}
input[type=range]{flex:1;min-width:200px;accent-color:var(--s1)}#dlabel{font-variant-numeric:tabular-nums;min-width:96px;font-weight:600}
.stats{display:flex;gap:18px;flex-wrap:wrap;padding:0 16px;max-width:1280px;margin:auto;color:var(--muted)}.stats b{color:var(--ink)}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:12px;padding:12px 16px 24px;max-width:1280px;margin:auto}
.card{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:6px;min-height:360px}
@media (max-width:820px){.grid{grid-template-columns:1fr}}
footer{max-width:1280px;margin:auto;padding:0 16px 24px;color:var(--muted);font-size:12px}
</style></head><body>
<header><h1>Implied volatility surfaces: SPX &amp; NDX index options</h1>
<p>CS 418, Team UIC Traders. SVI fits to end-of-day OPRA closing quotes, Oct 2025 to Jun 2026.</p></header>
<div class="controls">
<label>Index <select id="root"><option>SPX</option><option>NDX</option></select></label>
<button id="prev" aria-label="previous day">&#8592;</button><input id="slider" type="range" min="0" value="0" aria-label="date"><button id="next" aria-label="next day">&#8594;</button>
<span id="dlabel"></span></div>
<div class="stats" id="stats"></div>
<div class="grid"><div class="card" id="surf"></div><div class="card" id="smiles"></div><div class="card" id="term"></div><div class="card" id="hist"></div>
<div class="card" id="heat"></div><div class="card" id="prem"></div></div>
<footer>Surface: total variance interpolated linearly in maturity between fitted expiries (7 to 180 days). Smiles drawn only over each expiry's quoted strike range.
Realized vol = volatility of the index over the following 30 calendar days (blank for the last month).
Shaded days: "stress" surface regime (inverted term structure; k-means on daily surface shapes). Heatmap: mean ATM implied minus realized vol to expiry, by the month the option was priced.
Excess premium: how far implied vol is above what a fair forecast would give, exp(&minus;log excess) &minus; 1, after removing the skew of realized variance under a constant-vol null.
Bars: 95% moving-block bootstrap over trade dates; a bar that crosses zero means no detectable premium.</footer>
<script>
// all data, filled in by Python
const All_Data = __DATA__;

// read a color from the CSS
function Css_Color(Name) {
  return getComputedStyle(document.documentElement).getPropertyValue(Name).trim();
}

// one fit row is [T, a, b, rho, m, s, k_min, k_max, atm_iv]
function Total_Variance(Fit, K) {
  const Shift = K - Fit[4];
  return Fit[1] + Fit[2] * (Fit[3] * Shift + Math.sqrt(Math.pow(Shift, 2) + Math.pow(Fit[5], 2)));
}

// implied vol from variance
function Implied_Vol_At(Fit, K) {
  return Math.sqrt(Math.max(Total_Variance(Fit, K), 1e-12) / Fit[0]);
}

// find a page element
function Get_Element(Id) {
  return document.getElementById(Id);
}

// what is on screen
let Current_Root = "SPX";
let Current_Index = 0;

// shared chart style
function Make_Layout(Title, X_Title, Y_Title, Extra) {
  const Layout = {title:{text:Title, font:{size:14, color:Css_Color('--ink')}}, paper_bgcolor:Css_Color('--panel'),
    plot_bgcolor:Css_Color('--panel'), font:{color:Css_Color('--muted'), size:11}, margin:{l:52, r:14, t:40, b:44},
    xaxis:{title:X_Title, gridcolor:Css_Color('--line'), zeroline:false},
    yaxis:{title:Y_Title, gridcolor:Css_Color('--line'), zeroline:false},
    legend:{orientation:'h', y:-0.22}, hovermode:'closest'};

  // add or replace settings
  if (Extra) {
    for (const Key in Extra) {
      Layout[Key] = Extra[Key];
    }
  }
  return Layout;
}

const Plot_Config = {displaylogo:false, responsive:true};

// evenly spaced numbers
function Even_Steps(Start, Stop, Count) {
  const Values = [];
  for (let I = 0; I < Count; I++) {
    Values.push(Start + (Stop - Start) * I / (Count - 1));
  }
  return Values;
}

// list times 100, keeping blanks
function Times_Hundred(Values) {
  const Result = [];
  for (let I = 0; I < Values.length; I++) {
    if (Values[I] == null) {
      Result.push(null);
    } else {
      Result.push(Values[I] * 100);
    }
  }
  return Result;
}

// number as text, or n/a
function Percent_Text(Value, Suffix) {
  if (Value != null) {
    return (Value * 100).toFixed(1) + Suffix;
  }
  return 'n/a';
}

// numbers above the charts
function Show_Stats(Data, Fits) {
  let Regime = null;
  if (Data.regime) {
    Regime = Data.regime[Current_Index];
  }

  let Html = '';
  if (Regime) {
    Html = Html + '<span>surface regime <b>' + Regime + '</b></span>';
  }
  Html = Html + '<span>30-day ATM IV <b>' + Percent_Text(Data.iv30[Current_Index], '%') + '</b></span>';
  Html = Html + '<span>realized next 30d <b>' + Percent_Text(Data.rv30[Current_Index], '%') + '</b></span>';
  Html = Html + '<span>30-day skew (95%&minus;105%) <b>' + Percent_Text(Data.skew30[Current_Index], ' pts') + '</b></span>';
  Html = Html + '<span>expiries fitted <b>' + Fits.length + '</b></span>';
  Get_Element('stats').innerHTML = Html;
}

// first expiry at or past T
function Bracket_Position(Fits, Years) {
  let Position = -1;
  for (let I = 0; I < Fits.length; I++) {
    if (Fits[I][0] >= Years) {
      Position = I;
      break;
    }
  }
  if (Position <= 0) {
    Position = 1;
  }
  return Position;
}

// 3D surface chart
function Draw_Surface(Fits) {
  const K_Grid = [];
  for (let I = 0; I < 50; I++) {
    K_Grid.push(-0.15 + 0.2 * I / 49);
  }
  const Shortest = 7 / 365;
  const Longest = Math.min(180 / 365, Fits[Fits.length - 1][0]);
  const Year_Grid = Even_Steps(Shortest, Longest, 40);

  // vol at each grid point
  const Vol_Grid = [];
  for (let Row = 0; Row < Year_Grid.length; Row++) {
    const Years = Year_Grid[Row];
    const Position = Bracket_Position(Fits, Years);
    const Before = Fits[Position - 1];
    const After = Fits[Position];
    const Weight = (Years - Before[0]) / (After[0] - Before[0]);
    const Vol_Row = [];
    for (let Col = 0; Col < K_Grid.length; Col++) {
      const K = K_Grid[Col];
      // blend the two smiles
      const Variance = Total_Variance(Before, K) * (1 - Weight) + Total_Variance(After, K) * Weight;
      Vol_Row.push(Math.sqrt(Math.max(Variance, 1e-12) / Years) * 100);
    }
    Vol_Grid.push(Vol_Row);
  }

  // axis values
  const Strike_Percent = [];
  for (let I = 0; I < K_Grid.length; I++) {
    Strike_Percent.push(Math.exp(K_Grid[I]) * 100);
  }
  const Days = [];
  for (let I = 0; I < Year_Grid.length; I++) {
    Days.push(Year_Grid[I] * 365);
  }

  Plotly.react('surf', [{type:'surface', x:Strike_Percent, y:Days, z:Vol_Grid, colorscale:'Blues', reversescale:true,
    showscale:false, hovertemplate:'strike %{x:.1f}% of fwd<br>%{y:.0f} days<br>IV %{z:.1f}%<extra></extra>'}],
    Make_Layout('Surface', '', '', {scene:{xaxis:{title:'strike, % of forward'}, yaxis:{title:'days'}, zaxis:{title:'IV %'},
    camera:{eye:{x:-1.5, y:-1.5, z:0.8}}}, margin:{l:0, r:0, t:40, b:0}}), Plot_Config);
}

// expiry closest to a day count
function Closest_Fit(Fits, Target_Days) {
  let Best = Fits[0];
  for (let I = 1; I < Fits.length; I++) {
    if (Math.abs(Fits[I][0] * 365 - Target_Days) < Math.abs(Best[0] * 365 - Target_Days)) {
      Best = Fits[I];
    }
  }
  return Best;
}

// smiles at 1, 7, 30, 90 days
function Draw_Smiles(Fits) {
  const Colors = [Css_Color('--s1'), Css_Color('--s2'), Css_Color('--s3'), Css_Color('--s4')];
  const Target_Days = [1, 7, 30, 90];
  const Traces = [];

  for (let I = 0; I < Target_Days.length; I++) {
    const Fit = Closest_Fit(Fits, Target_Days[I]);

    // strike range to draw
    const Spread = Fit[8] * Math.sqrt(Fit[0]);
    const Low = Math.max(Fit[6], -4.5 * Spread);
    const High = Math.min(Fit[7], 2.5 * Spread);
    const K_Values = Even_Steps(Low, High, 120);

    // points on the smile
    const X_Values = [];
    const Y_Values = [];
    for (let J = 0; J < K_Values.length; J++) {
      X_Values.push(Math.exp(K_Values[J]) * 100);
      Y_Values.push(Implied_Vol_At(Fit, K_Values[J]) * 100);
    }

    Traces.push({x:X_Values, y:Y_Values, mode:'lines', line:{color:Colors[I], width:2},
      name:Math.round(Fit[0] * 365) + '-day', hovertemplate:'strike %{x:.1f}%<br>IV %{y:.1f}%<extra>%{fullData.name}</extra>'});
  }
  Plotly.react('smiles', Traces, Make_Layout('Smiles by expiry', 'strike, % of forward', 'implied vol %'), Plot_Config);
}

// ATM vol by expiry
function Draw_Term(Fits) {
  const Days = [];
  const Atm_Vols = [];
  for (let I = 0; I < Fits.length; I++) {
    Days.push(Fits[I][0] * 365);
    Atm_Vols.push(Fits[I][8] * 100);
  }
  Plotly.react('term', [{x:Days, y:Atm_Vols, mode:'lines+markers', line:{color:Css_Color('--s1'), width:2},
    marker:{size:6}, hovertemplate:'%{x:.0f} days: %{y:.1f}%<extra></extra>', name:'ATM IV'}],
    Make_Layout('ATM implied vol by expiry', 'days to expiry', 'ATM IV %',
      {xaxis:{title:'days to expiry', type:'log', gridcolor:Css_Color('--line')}}), Plot_Config);
}

// shade the stress-regime days
function Stress_Shapes(Data) {
  if (!Data.regime) {
    return [];
  }
  const Shapes = [];
  let Start = null;
  for (let I = 0; I < Data.regime.length; I++) {
    const Regime_Name = Data.regime[I];
    let Is_Stress = false;
    if (Regime_Name && Regime_Name.startsWith('stress')) {
      Is_Stress = true;
    }

    // a stress run begins
    if (Is_Stress && Start === null) {
      Start = I;
    }

    // a stress run ends
    const Is_Last = I === Data.regime.length - 1;
    if ((!Is_Stress || Is_Last) && Start !== null) {
      let End = I - 1;
      if (Is_Stress) {
        End = I;
      }
      Shapes.push({type:'rect', x0:Data.dates[Start], x1:Data.dates[End], yref:'paper', y0:0, y1:1,
        fillcolor:'#e34948', opacity:0.16, line:{width:0}, layer:'below'});
      Start = null;
    }
  }
  return Shapes;
}

// implied vs realized history
function Draw_History(Data, Date_Text) {
  const Shapes = Stress_Shapes(Data);
  // dotted line on today
  Shapes.push({type:'line', x0:Date_Text, x1:Date_Text, yref:'paper', y0:0, y1:1,
    line:{color:Css_Color('--grey'), width:1, dash:'dot'}});

  Plotly.react('hist', [
    {x:Data.dates, y:Times_Hundred(Data.iv30), mode:'lines', name:'30-day implied', line:{color:Css_Color('--s1'), width:2}},
    {x:Data.dates, y:Times_Hundred(Data.rv30), mode:'lines', name:'realized, next 30 days', line:{color:Css_Color('--ink'), width:1.5}}],
    Make_Layout('Implied vs realized (30 days)', '', 'vol %', {hovermode:'x unified', shapes:Shapes}), Plot_Config);
}

// premium heatmap (Viz 4)
function Draw_Heatmap(Data, Date_Text) {
  const Heat = Data.heat;
  const Month_Position = Heat.months.indexOf(Date_Text.slice(0, 7));

  // box around this month
  let Shapes = [];
  if (Month_Position >= 0) {
    Shapes = [{type:'rect', x0:Month_Position - 0.5, x1:Month_Position + 0.5, y0:-0.5, y1:Heat.tenors.length - 0.5,
      line:{color:Css_Color('--ink'), width:1.5}}];
  }

  Plotly.react('heat', [{type:'heatmap', x:Heat.months, y:Heat.tenors, z:Heat.z, zmid:0, zmin:-8, zmax:8,
    colorscale:[[0, '#e34948'], [0.5, Css_Color('--panel')], [1, Css_Color('--s1')]], colorbar:{title:{text:'pts'}, thickness:10},
    hovertemplate:'priced %{x}, %{y}<br>implied - realized %{z:.1f} vol pts<extra></extra>'}],
    Make_Layout('Implied minus realized, by month priced and tenor', 'month priced', 'days to expiry',
      {xaxis:{title:'month priced', type:'category', gridcolor:Css_Color('--line')},
       yaxis:{title:'days to expiry', type:'category', gridcolor:Css_Color('--line')}, shapes:Shapes}), Plot_Config);
}

// excess premium by tenor (F2)
function Draw_Premium(Data) {
  if (!Data.prem) {
    Get_Element('prem').textContent = 'Run notebooks/final_analyses.ipynb, then rebuild, to add this chart.';
    return;
  }
  const Premium = Data.prem;

  // one color per index
  let Color = Css_Color('--s2');
  if (Current_Root === 'SPX') {
    Color = Css_Color('--s1');
  }

  // error bar lengths
  const Up = [];
  const Down = [];
  for (let I = 0; I < Premium.mid.length; I++) {
    Up.push(Premium.hi[I] - Premium.mid[I]);
    Down.push(Premium.mid[I] - Premium.lo[I]);
  }

  Plotly.react('prem', [{x:Premium.tenor, y:Premium.mid, type:'scatter', mode:'markers', marker:{size:10, color:Color},
    error_y:{type:'data', symmetric:false, array:Up, arrayminus:Down, color:Css_Color('--muted')},
    hovertemplate:'%{x}: implied %{y:.1f}% above fair<extra></extra>', name:Current_Root}],
    Make_Layout('Excess premium by tenor (net of the fair-pricing effect)', 'days to expiry', 'implied vol above fair, %',
      {shapes:[{type:'line', xref:'paper', x0:0, x1:1, y0:0, y1:0, line:{color:Css_Color('--ink'), width:1}}]}), Plot_Config);
}

// redraw everything
function Draw() {
  const Data = All_Data[Current_Root];
  const Date_Text = Data.dates[Current_Index];
  const Fits = Data.fits[Date_Text];
  Get_Element('dlabel').textContent = Date_Text;
  Show_Stats(Data, Fits);
  Draw_Surface(Fits);
  Draw_Smiles(Fits);
  Draw_Term(Fits);
  Draw_History(Data, Date_Text);
  Draw_Heatmap(Data, Date_Text);
  Draw_Premium(Data);
}

// switch index, keep the date
function Set_Root(New_Root) {
  const Old_Date = All_Data[Current_Root].dates[Current_Index];
  Current_Root = New_Root;
  const Dates = All_Data[Current_Root].dates;
  Get_Element('slider').max = Dates.length - 1;
  Current_Index = Math.max(0, Dates.indexOf(Old_Date));
  Get_Element('slider').value = Current_Index;
  Draw();
}

// buttons and slider
Get_Element('root').onchange = function (Event) {
  Set_Root(Event.target.value);
};
Get_Element('slider').oninput = function (Event) {
  Current_Index = Number(Event.target.value);
  Draw();
};
Get_Element('prev').onclick = function () {
  Current_Index = Math.max(0, Current_Index - 1);
  Get_Element('slider').value = Current_Index;
  Draw();
};
Get_Element('next').onclick = function () {
  Current_Index = Math.min(All_Data[Current_Root].dates.length - 1, Current_Index + 1);
  Get_Element('slider').value = Current_Index;
  Draw();
};
window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', Draw);

// start on 27 March 2026
Get_Element('slider').max = All_Data[Current_Root].dates.length - 1;
Current_Index = All_Data[Current_Root].dates.indexOf('2026-03-27');
if (Current_Index < 0) {
  Current_Index = 0;
}
Get_Element('slider').value = Current_Index;
Draw();
</script></body></html>
"""


def Main() -> None:
    Output_File.parent.mkdir(exist_ok=True)
    Data_Text = json.dumps(Make_Payload(), separators=(",", ":"))
    Output_File.write_text(Page_Html.replace("__DATA__", Data_Text), encoding="utf-8")
    print(f"wrote {Output_File} ({Output_File.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    Main()
