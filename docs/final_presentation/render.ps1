# Export every slide of a .pptx to PNG with PowerPoint (for checking the layout).  usage: render.ps1 <deck.pptx> <outdir>
param([string]$deck, [string]$out)
$deck = (Resolve-Path $deck).Path
New-Item -ItemType Directory -Force $out | Out-Null
$out = (Resolve-Path $out).Path
Get-ChildItem $out -Filter *.png | Remove-Item -Force
$app = New-Object -ComObject PowerPoint.Application
$p = $app.Presentations.Open($deck, $true, $false, $false)
$i = 0
foreach ($s in $p.Slides) { $i++; $s.Export((Join-Path $out ("slide{0:D2}.png" -f $i)), "PNG", 1600, 900) }
$p.Close()
$app.Quit()
"exported $i slides"
