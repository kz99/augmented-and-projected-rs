"""Regenerate the PCS figures and timing rows from the authenticated trial files."""
from .suite import HERE, CODES, OPTIMIZED, projection_widths
import math, csv

COLORS=dict(zip(CODES.values(),['elliptic','projected','ligerito']))

# Keep the original code names as keys in the archived measurements and certificates.
ABBREV = {CODES['elliptic']: 'EC-ARS',
          CODES['projected']: 'PRS', CODES['scalar-johnson-ood']: 'RS'}

STAR = CODES['projected'] + '*'
PAPER_ORDER = (CODES['elliptic'], CODES['projected'], STAR, CODES['scalar-johnson-ood'])
ABBREV[STAR] = r'PRS\(^{*}\)'
COLORS[STAR] = 'optimized'


def table_rows(rows):
    lines=[]
    prev=None
    for r in rows:
        if r['variables']!=prev:
            prev=r['variables']
            lines+=[r'\midrule',rf'\multicolumn{{5}}{{@{{}}l}}{{\textit{{\(2^{{{prev}}}\) message symbols}}}} \\']
        if r['code']==CODES['elliptic']:lines.append(r'\addlinespace[2pt]')
        lines.append(r'{short_code} & \(1/{rate}\) & {prover_ms:,.2f} & {verify_ms:.3f} & {total_KiB:.2f} \\'.format(short_code=ABBREV[r['code']], **r))
    return '\n'.join(lines)+'\n'


def fold_tables(rows, *, cases, root):
    """Generate every fold row from the active plan, with exact agreement thresholds."""
    with (root/'certificates.csv').open() as f:
        by_key={(int(c['log_symbols']),int(c['initial_rate'][2:]),c['code'],int(c['stage'])):c for c in csv.DictReader(f)}
    irender=lambda x: r"\(2^{%d}\)"%(x.bit_length()-1)
    pretty=lambda x: r'\(2^{%d}\)'%(x.bit_length()-1) if x>=16384 and (x & (x-1))==0 else f'{x:,}'
    out=[]
    labels = {v: k for k,v in CODES.items()}
    labels[STAR] = OPTIMIZED
    for label in PAPER_ORDER:
        key = labels[label]
        aug = key == 'elliptic'
        projected = key in ('projected', OPTIMIZED)
        caption = ABBREV[label]
        cols=[r'Message',r'Fold',r'\(n\)',r'\(k/n\)']
        if aug: cols.extend([r'\(h\)',r'\(d\)',r'\(w\)',r'\(hw/n\)'])
        if projected:cols.append(r'\(w\)')
        column = r'\shortstack{Agreement\\Threshold}'
        cols.extend([column,r'\(L\)','OOD/row','Queries'])
        out.extend([r'\begin{table}[!htbp]',r'\caption{\textbf{'+caption+'}}',r'\label{tab:folds-'+key+'}',
                    r'\smallskip',r'\centering\small',r'\setlength{\tabcolsep}{'+('2.7' if aug else '5')+'pt}',
                    r'\begin{tabular}{@{}'+'r'*len(cols)+'@{}}',r'\toprule',' & '.join(cols)+r' \\',r'\midrule'])
        first=True
        for rec in cases:
            if rec.get('variant',rec['protocol']) != key: continue
            if not first:out.append(r'\addlinespace[3pt]')
            first=False
            stages = rec['schedule'].rounds
            for j,s in enumerate(stages,1):
                v=rec['variables']
                cert=by_key.pop((v,rec['rate'],label,j))
                k, n, h, d, w = s.k, s.n, s.checks, s.spacing, s.window
                A = s.agreement
                assert (k,n,A)==tuple(int(cert[x]) for x in ('k','n','A_initial'))
                assert s.ood_samples == int(cert['full_radius_ood_counting'])
                assert s.queries == int(cert['full_radius_queries_100'])
                assert s.second_batch == 0 and s.loss == (0, 0, 0, 0)
                line=[pretty(1<<v) if j==1 else '',str(j),irender(n),rf'\(1/{n//k}\)']
                if aug:line+=[pretty(h),str(d),str(w),f'{h*w/n:.2f}']
                if projected:
                    width = projection_widths(rec)[j-1]
                    line.append(str(width))
                    cap = cert['full_radius_list_cap']
                    assert 1 <= int(cap) <= width
                else:cap=r'\(2^{'+str(s.list_bits)+'}\)'
                line+=[f'{100*A/n:.2f}'+r'\%',cap,str(s.ood_samples),str(s.queries)]
                assert len(line)==len(cols)
                out.append(' & '.join(line)+r' \\')
        out.extend([r'\bottomrule',r'\end{tabular}',r'\end{table}',''])
    assert not by_key
    return '\n'.join(out)


def figure(rows):
    lines=[(HERE/'plot-head.tex').read_text().rstrip()]
    # The legend uses the same colors outside the groupplot.
    lines[0] = lines[0].replace(r'\tikzset{', r'\definecolor{optimized}{HTML}{007C65}' + '\n' + r'\tikzset{', 1)
    for v,xrange,yrange,xt,yt in [
         (16,(1.3,10),(31,88),'1.5,2,3,4,6,8','40,50,60,70,80'),
         (20,(13,150),(48,141),'15,20,40,80,120','60,80,100,120'),
         (24,(210,3100),(75,188),'250,500,1000,2000','90,110,130,150,170')]:
        pts=sorted((r for r in rows if r['variables']==v),key=lambda r:(r['prover_ms'],r['total_KiB']))
        lo,hi=xrange
        lo=min(lo,pts[0]['prover_ms']/1.12)
        hi=max(hi,pts[-1]['prover_ms']*1.14)
        tick = 2 * int(xt.split(',')[-1])
        while tick < hi:
            xt += f',{tick}'
            tick *= 2
        ymin,ymax=yrange
        ymin=min(ymin,int(min(p["total_KiB"] for p in pts))-5)
        ymax=max(ymax,int(max(p["total_KiB"] for p in pts))+8)
        lines.append(rf'\nextgroupplot[title={{$2^{{{v}}}$ message symbols}},xmin={lo:.3f},xmax={hi:.3f},ymin={ymin},ymax={ymax},xtick={{{xt}}},ytick={{{yt}}}]')
        front=[]; points=[]; xy=[]
        best=math.inf
        for r in pts:
            x,y=r['prover_ms'],r['total_KiB']
            assert ymin<y<ymax
            xy.append((380*math.log(x/lo)/math.log(hi/lo),110*(y-ymin)/(ymax-ymin)))
            points.append(f'{x:.7f},{y:.7f}')
            if y<best:
                front.append(len(points)-1)
                best=y
        lines.append(r'\addplot[draw=muted,densely dashed,line width=.85pt,no marks] coordinates {'+' '.join('('+points[i]+')' for i in front)+'};')
        # Anchor leaders at the measured coordinates. Separate the labels
        # even when both members of a close pair are on the frontier.
        close={i for i,(x,y) in enumerate(xy)
               if any(i!=j and math.hypot(x-u,y-w)<4 for j,(u,w) in enumerate(xy))}
        paired = set()
        if v == 20:
            # Keep the nearly coincident ARS and PRS visible at their true coordinates.
            paired = {i for i,r in enumerate(pts) if r['rate']==16 and
                      r['code'] in (CODES['elliptic'], CODES['projected'])}
            if not paired <= close:
                paired.clear()
        for i in sorted(range(len(pts)),key=lambda i:(i in front) != (i in close)):
            kind='front' if i in front else 'dot'
            style=COLORS[pts[i]['code']]
            if i in paired:
                side = 'east' if i == min(paired) else 'west'
                lines.append(rf'\node[dot,fill={style},anchor={side},minimum size=8pt] (pair{i}) at (axis cs:{points[i]}) {{}};')
                if i in front:
                    lines.append(rf'\node[front,fill=white,draw=none,minimum size=5.5pt] at (pair{i}.center) {{}};')
            elif i in close:
                neighbor = min((j for j in close if i != j), key=lambda j: math.dist(xy[i], xy[j]))
                dx,dy=(-36,24) if i < neighbor else (32,24)
                lines.append(rf'\draw[{style},thin] (axis cs:{points[i]}) -- ++({dx}pt,{dy}pt);')
                abbr=ABBREV[pts[i]['code']]
                rate=pts[i]['rate']
                lines.append(rf'\node[ratelabel,text={style},xshift={dx}pt,yshift={dy}pt] at (axis cs:{points[i]}) {{{abbr} \(1/{rate}\)}};')
                # Show the outer halves of the two symbols at the true positions.
                side = -9 if i < neighbor else 9
                lines.append(r'\begin{scope}')
                lines.append(rf'\clip ($(axis cs:{points[i]})+(0pt,-9pt)$) rectangle ++({side}pt,18pt);')
                lines.append(rf'\node[{kind},fill={style},scale=1.15] at (axis cs:{points[i]}) {{}};')
                lines.append(r'\end{scope}')
            else:
                lines.append(rf'\node[{kind},fill={style}] at (axis cs:{points[i]}) {{}};')
        labels=[]
        if paired:
            i,j = sorted(paired)
            lines.append(rf'\node[ratelabel,yshift=6pt] at ($(pair{i}.center)!0.5!(pair{j}.center)$) {{\(1/16\)}};')
            labels.append((xy[i][0], xy[i][1]+11))
        for i,(x,y) in enumerate(xy):
            if i in close:continue
            candidates=[(0,5),(-12,5),(12,5),(0,-16),(-19,-4),(19,-4),(-12,-16),(12,-16)]
            def penalty(pair):
                dx,dy=pair
                a,b=x+dx,y+dy+5
                hits=sum(abs(a-c)<16 and abs(b-d)<9.5 for c,d in xy)
                near=sum(abs(a-c)<25 and abs(b-d)<11 for c,d in labels)
                return 500*hits+1000*near+200*(a<11 or a>369 or b<6 or b>104)+candidates.index(pair)
            dx,dy=min(candidates,key=penalty)
            labels.append((x+dx,y+dy+5))
            rate=pts[i]['rate']
            lines.append(rf'\node[ratelabel,xshift={dx}pt,yshift={dy}pt] at (axis cs:{points[i]}) {{\(1/{rate}\)}};')
    tail = 'plot-tail-four.tex'
    lines.append((HERE/tail).read_text().rstrip())
    return '\n'.join(lines)+'\n'

