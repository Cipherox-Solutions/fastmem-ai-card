import sys
out = sys.argv[1]
grid = []
for r in range(8):
    for c in range(8):
        x = 352 + c*37; y = 262 + r*25
        grid.append(f'<rect x="{x}" y="{y}" width="30" height="20" rx="3" fill="#ffffff" stroke="#16a34a"/>')
grid = "\n    ".join(grid)

svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 1010" width="100%" font-family="Segoe UI, Arial, sans-serif">
  <defs>
    <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M0,0 L10,5 L0,10 z" fill="#475569"/>
    </marker>
    <style>
      .title {{ font-size: 22px; font-weight: 700; fill: #0f172a; }}
      .h {{ font-size: 15px; font-weight: 700; fill: #0f172a; }}
      .t {{ font-size: 13px; fill: #334155; }}
      .s {{ font-size: 12px; fill: #64748b; }}
      .line {{ stroke: #475569; stroke-width: 2; fill: none; }}
    </style>
  </defs>
  <rect width="1000" height="1010" fill="#ffffff"/>
  <text x="500" y="32" text-anchor="middle" class="title">Inside one compute chip</text>

  <!-- chip outline -->
  <rect x="20" y="50" width="960" height="612" rx="16" fill="#f8fafc" stroke="#0f172a" stroke-width="2.5"/>

  <!-- top row -->
  <rect x="40" y="70" width="260" height="70" rx="10" fill="#ede9fe" stroke="#8b5cf6" stroke-width="2"/>
  <text x="170" y="98" text-anchor="middle" class="h">Chip-to-chip links</text>
  <text x="170" y="120" text-anchor="middle" class="s">activations to/from other chips (KB)</text>
  <rect x="330" y="70" width="340" height="70" rx="10" fill="#e0e7ff" stroke="#6366f1" stroke-width="2"/>
  <text x="500" y="98" text-anchor="middle" class="h">Sequencer + expert router</text>
  <text x="500" y="120" text-anchor="middle" class="s">runs the layer program · picks top-k experts · issues prefetch</text>
  <rect x="700" y="70" width="260" height="70" rx="10" fill="#e0e7ff" stroke="#6366f1" stroke-width="2"/>
  <text x="830" y="98" text-anchor="middle" class="h">DMA engines</text>
  <text x="830" y="120" text-anchor="middle" class="s">move weights + KV between DRAM and SRAM</text>

  <!-- left column: SRAM -->
  <text x="60" y="166" class="s">ON-CHIP SRAM</text>
  <rect x="60" y="172" width="230" height="64" rx="8" fill="#fef9c3" stroke="#ca8a04" stroke-width="2"/>
  <text x="175" y="198" text-anchor="middle" class="h">Weight SRAM A</text>
  <text x="175" y="218" text-anchor="middle" class="s">experts of current layer</text>
  <rect x="60" y="244" width="230" height="64" rx="8" fill="#fef9c3" stroke="#ca8a04" stroke-width="2"/>
  <text x="175" y="270" text-anchor="middle" class="h">Weight SRAM B</text>
  <text x="175" y="290" text-anchor="middle" class="s">prefetch: next layer's experts</text>
  <rect x="60" y="326" width="230" height="64" rx="8" fill="#fef3c7" stroke="#d97706" stroke-width="2"/>
  <text x="175" y="352" text-anchor="middle" class="h">Activation SRAM</text>
  <text x="175" y="372" text-anchor="middle" class="s">hidden state ~14 KB · layer in/out</text>
  <rect x="60" y="408" width="230" height="84" rx="8" fill="#fce7f3" stroke="#db2777" stroke-width="2"/>
  <text x="175" y="434" text-anchor="middle" class="h">KV buffer SRAM</text>
  <text x="175" y="454" text-anchor="middle" class="s">streams past K,V of this layer</text>
  <text x="175" y="472" text-anchor="middle" class="s">from DRAM in tiles for attention</text>

  <!-- center: dequant + MAC array -->
  <rect x="330" y="172" width="340" height="40" rx="8" fill="#ffffff" stroke="#16a34a" stroke-width="2"/>
  <text x="500" y="197" text-anchor="middle" class="t">Dequantize: 4-bit weight × scale</text>
  <line x1="500" y1="212" x2="500" y2="226" class="line" marker-end="url(#arrow)"/>
  <rect x="330" y="228" width="340" height="264" rx="10" fill="#dcfce7" stroke="#16a34a" stroke-width="2"/>
  <text x="500" y="250" text-anchor="middle" class="h">MAC array · 32×32 PEs (shown 8×8)</text>
    {grid}
  <text x="500" y="484" text-anchor="middle" class="s">weights stream through once per token</text>

  <!-- right: vector unit + PE zoom -->
  <rect x="700" y="172" width="260" height="140" rx="10" fill="#cffafe" stroke="#0891b2" stroke-width="2"/>
  <text x="830" y="196" text-anchor="middle" class="h">Vector unit (BF16)</text>
  <text x="720" y="220" class="t">• RMSNorm</text>
  <text x="720" y="240" class="t">• softmax (attention)</text>
  <text x="720" y="260" class="t">• SiLU / gating</text>
  <text x="720" y="280" class="t">• RoPE positions</text>
  <text x="720" y="300" class="t">• router top-k</text>

  <rect x="700" y="326" width="260" height="166" rx="10" fill="#ffffff" stroke="#16a34a" stroke-width="2" stroke-dasharray="6 4"/>
  <text x="830" y="348" text-anchor="middle" class="h">One PE (zoom)</text>
  <rect x="716" y="362" width="104" height="34" rx="5" fill="#fef9c3" stroke="#ca8a04"/>
  <text x="768" y="384" text-anchor="middle" class="s">weight reg</text>
  <rect x="840" y="362" width="104" height="34" rx="5" fill="#fef3c7" stroke="#d97706"/>
  <text x="892" y="384" text-anchor="middle" class="s">activation reg</text>
  <line x1="768" y1="396" x2="818" y2="412" class="line" marker-end="url(#arrow)"/>
  <line x1="892" y1="396" x2="842" y2="412" class="line" marker-end="url(#arrow)"/>
  <circle cx="830" cy="424" r="13" fill="#ffffff" stroke="#475569" stroke-width="2"/>
  <text x="830" y="429" text-anchor="middle" class="h">×</text>
  <line x1="830" y1="437" x2="830" y2="450" class="line" marker-end="url(#arrow)"/>
  <rect x="770" y="452" width="120" height="30" rx="5" fill="#dcfce7" stroke="#16a34a"/>
  <text x="830" y="472" text-anchor="middle" class="s">+ accumulator reg</text>

  <!-- flows -->
  <line x1="290" y1="240" x2="328" y2="192" class="line" marker-end="url(#arrow)"/>
  <line x1="290" y1="358" x2="328" y2="358" class="line" marker-end="url(#arrow)"/>
  <line x1="290" y1="450" x2="328" y2="450" class="line" marker-start="url(#arrow)" marker-end="url(#arrow)"/>
  <line x1="670" y1="250" x2="698" y2="250" class="line" marker-end="url(#arrow)"/>
  <path d="M 830 312 V 320 H 685 V 510 H 312 V 382 H 292" class="line" marker-end="url(#arrow)"/>
  <text x="500" y="526" text-anchor="middle" class="s">result → next layer input</text>

  <!-- on-chip network -->
  <rect x="40" y="540" width="920" height="30" rx="6" fill="#e2e8f0" stroke="#64748b"/>
  <text x="500" y="560" text-anchor="middle" class="t">On-chip network (DMA ↔ SRAMs ↔ links)</text>
  <line x1="45" y1="540" x2="45" y2="204" class="line"/>
  <line x1="45" y1="204" x2="58" y2="204" class="line" marker-end="url(#arrow)"/>
  <line x1="45" y1="276" x2="58" y2="276" class="line" marker-end="url(#arrow)"/>
  <line x1="175" y1="540" x2="175" y2="494" class="line" marker-start="url(#arrow)" marker-end="url(#arrow)"/>
  <line x1="830" y1="140" x2="830" y2="158" class="line"/>
  <line x1="170" y1="140" x2="170" y2="158" class="line"/>

  <!-- memory controllers -->
  <line x1="500" y1="570" x2="500" y2="588" class="line" marker-start="url(#arrow)" marker-end="url(#arrow)"/>
  <rect x="40" y="590" width="920" height="52" rx="8" fill="#dbeafe" stroke="#2563eb" stroke-width="2"/>
  <text x="500" y="613" text-anchor="middle" class="h">DRAM controllers + PHYs ×8–16</text>
  <text x="500" y="632" text-anchor="middle" class="s">one per channel · ~250 GB/s total per chip</text>

  <!-- off-chip DRAM -->
  <line x1="200" y1="642" x2="200" y2="696" class="line" marker-start="url(#arrow)" marker-end="url(#arrow)"/>
  <line x1="500" y1="642" x2="500" y2="696" class="line" marker-start="url(#arrow)" marker-end="url(#arrow)"/>
  <line x1="800" y1="642" x2="800" y2="696" class="line" marker-start="url(#arrow)" marker-end="url(#arrow)"/>
  <text x="980" y="680" text-anchor="end" class="s">off-chip ↓</text>
  <rect x="40" y="698" width="560" height="62" rx="8" fill="#dbeafe" stroke="#2563eb" stroke-width="2"/>
  <text x="320" y="724" text-anchor="middle" class="h">Expert weights · this chip's slice</text>
  <text x="320" y="744" text-anchor="middle" class="s">bulk of the ~256 GB</text>
  <rect x="608" y="698" width="170" height="62" rx="8" fill="#fce7f3" stroke="#db2777" stroke-width="2"/>
  <text x="693" y="724" text-anchor="middle" class="h">KV cache</text>
  <text x="693" y="744" text-anchor="middle" class="s">this chip's heads</text>
  <rect x="786" y="698" width="174" height="62" rx="8" fill="#e0f2fe" stroke="#0284c7" stroke-width="2"/>
  <text x="873" y="724" text-anchor="middle" class="h">Attention + shared</text>
  <text x="873" y="744" text-anchor="middle" class="s">used every token</text>

  <!-- notes -->
  <text x="40" y="800" class="h">Per layer, per token</text>
  <text x="40" y="822" class="t">1. Router picks experts; DMA streams their weights DRAM → SRAM B while the array computes from SRAM A.</text>
  <text x="40" y="842" class="t">2. The activation vector is broadcast across the array; each 4-bit weight is used once, then dropped.</text>
  <text x="40" y="862" class="t">3. Vector unit does norm, softmax, gating, RoPE; the result goes to Activation SRAM as the next layer's input.</text>
  <text x="40" y="882" class="t">4. Attention: the new K,V are appended to the KV cache in DRAM; past K,V stream through the KV buffer in tiles.</text>

  <text x="40" y="918" class="h">KV cache sizing (whole conversation, all layers)</text>
  <text x="40" y="940" class="t">MLA (DeepSeek / Kimi style): ~70 KB per token → ~9 GB at 128K context · GQA models: ~250 KB per token → ~30 GB.</text>
  <text x="40" y="960" class="t">It is read on every token, so at long context KV reads compete with weight reads. Fixes: 8/4-bit KV, sparse attention.</text>
  <text x="40" y="986" class="s">Sizing: 32×32 PEs at ~1 GHz ≈ 1 TMAC/s, matching ~250 GB/s of 4-bit weights per chip. Extra PEs only speed up prompt processing.</text>
</svg>
'''
open(out, 'w', encoding='utf-8').write(svg)
