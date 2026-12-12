import json, math
r=json.load(open('results.json'))
C,W=r['C50'],r['WA']; S=r['segments']; M=['LR','DT','RF','GBT','SVM','MLP','Hybrid']
def co(pts): return ' '.join(f'({x:.4g},{y:.4g})' for x,y in pts)
def pan(body,cap,lab,w='0.485'):
    return (f"\\begin{{minipage}}[t]{{{w}\\textwidth}}\\centering\\vspace{{0pt}}\n{body}\n\\captionof{{figure}}{{{cap}}}\\label{{fig:{lab}}}\n\\end{{minipage}}")
def page(p):
    return ("\\begin{figure}[p]\\centering\n"+p[0]+"\n\\par\\medskip\n"+p[1]+"\\hfill\n"+p[2]+"\n\\par\\medskip\n"+p[3]+"\\hfill\n"+p[4]+"\n\\end{figure}\n")
def axis(opts,body,pre=''):
    return f"\\begin{{tikzpicture}}{pre}\\begin{{axis}}[{opts}]\n{body}\n\\end{{axis}}\\end{{tikzpicture}}"
P=[]
# 1 waffle
b="\\begin{tikzpicture}[font=\\sffamily\\scriptsize]\n"
for i,(n,c) in enumerate(r['tenure']):
    x=(i%4)*4.2; y=-(i//4)*2.3; k=round(100*c/n); L='ABCDEFGHIJKL'[i]
    fill='black!4' if i<6 else 'black!10'
    b+=f"\\fill[{fill}] ({x},{y}) rectangle ++(4.1,-2.2);\n\\node[anchor=north west,font=\\sffamily\\bfseries\\small] at ({x},{y}) {{{L}}};\n"
    for q in range(100):
        st='fill=black' if q<k else 'fill=black!22'
        b+=f"\\fill[{st.split('=')[1]}] ({x+0.5+(q%10)*0.19:.3f},{y-0.2-(q//10)*0.19:.3f}) circle (0.072);"
    lo=0 if i==0 else 6*i+1
    b+=f"\n\\node[anchor=west,align=left] at ({x+2.45},{y-1.05}) {{{lo}--{6*i+6} mo\\\\\\textbf{{{100*c/n:.1f}\\%}}\\\\$n={n}$}};\n"
b+="\\end{tikzpicture}"
P.append(pan(b,"Sequential monitoring of churn across 12 tenure stages (IBM Watson telco data). Panels A--F cover months 0--36 and panels G--L months 37--72 (darker ground). Each panel has 100 dots; black dots give the churn percentage.","waffle",'1'))
# 2 combo
calls=r['calls']; lab=['0','1','2','3','4','5','6+']
base="width=0.86\\linewidth,height=5cm,xmin=-0.6,xmax=6.6,xtick={0,...,6},xticklabels={0,1,2,3,4,5,6+}"
b=("\\begin{tikzpicture}\n\\begin{axis}["+base+",axis y line*=left,ybar,bar width=8pt,ymin=0,ymax=2100,ylabel={Customers},xlabel={Customer service calls}]\n"
 f"\\addplot[fill=black!25] coordinates {{{co([(i,n) for i,n,_ in calls])}}};\n\\end{{axis}}\n"
 "\\begin{axis}["+base+",axis y line*=right,axis x line=none,ymin=0,ymax=75,ylabel={Churn rate (\\%)}]\n"
 f"\\addplot[black,thick,mark=*] coordinates {{{co([(i,100*c) for i,_,c in calls])}}};\n\\end{{axis}}\n\\end{{tikzpicture}}")
P.append(pan(b,"Bar--line chart (C50): customers (bars) and churn rate (line) by number of service calls.","calls"))
# 3 box
b=""; i=0
for con in ["Month-to-month","One year","Two year"]:
    for v,f in (("No","black!10"),("Yes","black!55")):
        lw,q1,md,q3,uw=r['box'][con+'|'+v]; pos=[0.8,1.2,1.8,2.2,2.8,3.2][i]; i+=1
        b+=f"\\addplot[boxplot prepared={{draw position={pos},lower whisker={lw},lower quartile={q1},median={md},upper quartile={q3},upper whisker={uw}}},fill={f},draw=black] coordinates {{}};\n"
P.append(pan(axis("boxplot/draw direction=y,boxplot/box extend=0.32,width=\\linewidth,height=5cm,xtick={1,2,3},xticklabels={Monthly,One year,Two year},ylabel={Monthly charges (USD)},xlabel={Contract (light: stayed; dark: churned)}",b),"Box plots (telco): monthly charges by contract type and churn outcome.","box"))
# 4 heatmap
names=['Tenure','Vmail','Day min','Eve min','Night min','Intl min','Intl calls','Serv. calls','Churn']
b="\\begin{tikzpicture}[font=\\tiny]\n"
for i,row in enumerate(r['corr']):
    for j,v in enumerate(row):
        g=min(100,round(100*math.sqrt(abs(v))))
        b+=f"\\filldraw[fill=black!{g},draw=white] ({j*0.56:.2f},{-i*0.45:.2f}) rectangle ++(0.56,-0.45);\\node[text={'white' if g>50 else 'black'}] at ({j*0.56+0.28:.2f},{-i*0.45-0.225:.3f}) {{{v:.2f}}};\n"
    b+=f"\\node[anchor=east] at (0,{-i*0.45-0.225:.3f}) {{{names[i]}}};\\node[anchor=east,rotate=55] at ({i*0.56+0.34:.2f},{-9*0.45-0.02:.2f}) {{{names[i]}}};\n"
b+="\\end{tikzpicture}"
P.append(pan(b,"Heat map of Pearson correlations (C50); shade follows $\\sqrt{|r|}$.","corr"))
# 5 scatter
mk=['*','square*','triangle*','o']; cl=['black','black!60','black!35','black']
b=""
for s in range(1,5):
    b+=f"\\addplot[only marks,mark={mk[s-1]},mark size=1.2pt,color={cl[s-1]}] coordinates {{{co([(x,y) for x,y,l in r['scatter'] if l==s])}}};\\addlegendentry{{S{s}}}\n"
P.append(pan(axis("width=\\linewidth,height=5cm,xlabel={Tenure (months)},ylabel={Monthly charges (USD)},legend columns=4,legend style={at={(0.5,1.02)},anchor=south,draw=none,font=\\scriptsize,/tikz/every even column/.append style={column sep=7pt}}",b),"Scatter plot of the four behavioural segments (random sample of 300 telco customers).","scatter"))
pages=[page(P)]; P=[]
# 6 flow
b=r"""\begin{tikzpicture}[font=\footnotesize,n/.style={draw,rounded corners=2pt,align=center,minimum height=1cm,text width=2.45cm,fill=black!6},a/.style={-{Stealth[length=2mm]},thick}]
\node[n] (d) at (0,0) {Public data\\C50 and telco};\node[n] (p) at (3.4,0) {One-hot encode,\\standardise};\node[n] (s) at (6.8,0) {Stratified 80:20 split};
\node[n] (rf) at (10.4,1.25) {Weighted Random Forest};\node[n] (gb) at (10.4,0) {Weighted boosting};\node[n] (lr) at (10.4,-1.25) {Weighted logistic regression};
\node[n,fill=black!75,text=white] (v) at (14,0) {Soft vote 2:2:1,\\cost threshold};
\node[n] (k) at (3.4,-1.8) {R, F, M proxies\\(telco)};\node[n] (g) at (6.8,-1.8) {$k$-means\\segments};
\draw[a] (d)--(p);\draw[a] (p)--(s);\draw[a] (s)--(8.6,0)|-(rf);\draw[a] (s)--(gb);\draw[a] (s)--(8.6,0)|-(lr);
\draw[a] (rf)-|(v);\draw[a] (gb)--(v);\draw[a] (lr)-|(v);\draw[a] (d)|-(k);\draw[a] (k)--(g);
\end{tikzpicture}"""
P.append(pan(b,"Flowchart of the executed pipeline: cost-sensitive ensemble (top) and behavioural segmentation (bottom).","flow",'1'))
# 7 radar
mx=[max(s[k] for s in S) for k in 'RFM']+[max(s['churn'] for s in S)]
b="\\begin{tikzpicture}[font=\\scriptsize]\n"
for f in (0.25,0.5,0.75,1):
    b+=f"\\draw[black!30] (90:{2*f}) -- (0:{2*f}) -- (270:{2*f}) -- (180:{2*f}) -- cycle;"
sty=['solid,black','dashed,black','solid,black!45','dotted,black']
for s,st in zip(S,sty):
    v=[s['R']/mx[0],s['F']/mx[1],s['M']/mx[2],s['churn']/mx[3]]
    b+=f"\n\\draw[{st},very thick] "+' -- '.join(f"({a}:{2*x:.3f})" for a,x in zip((90,0,270,180),v))+" -- cycle;"
b+="\n\\node[above] at (90:2) {Tenure};\\node[right,align=left] at (0:2) {Ser-\\\\vices};\\node[below] at (270:2) {Charges};\\node[left] at (180:2) {Churn};\n"
for i,st in enumerate(sty):
    b+=f"\\draw[{st},very thick] ({-2.6+1.5*i},-2.9) -- ++(0.55,0) node[right,black] {{S{i+1}}};"
b+="\n\\end{tikzpicture}"
P.append(pan(b,"Radar chart of segment profiles, each axis scaled to its maximum.","radar"))
# 8 bubble
b=""
for s in S:
    g=round(15+160*s['churn']); rad=math.sqrt(s['n'])/3.2
    b+=f"\\addplot[only marks,mark=*,mark size={rad:.2f}pt,mark options={{fill=black!{min(g,90)},draw=black}}] coordinates {{({s['R']:.2f},{s['M']:.2f})}};\n\\node[font=\\scriptsize,anchor=south] at (axis cs:{s['R']:.2f},{s['M']+rad*1.2+3:.2f}) {{S{s['seg']}: {100*s['churn']:.1f}\\%}};\n"
P.append(pan(axis("width=\\linewidth,height=5.3cm,xmin=-5,xmax=75,ymin=0,ymax=125,xlabel={Mean tenure (months)},ylabel={Mean monthly charges (USD)}",b),"Bubble chart: area follows segment size, darkness and label give churn rate.","bubble"))
# 9 donut
tot=sum(s['n'] for s in S); a=90; b="\\begin{tikzpicture}[font=\\scriptsize]\n"
for s,sh in zip(S,[85,60,30,12]):
    e=a-360*s['n']/tot; mid=(a+e)/2
    b+=f"\\filldraw[fill=black!{sh},draw=white,thick] ({a:.2f}:1.1) -- ({a:.2f}:2) arc ({a:.2f}:{e:.2f}:2) -- ({e:.2f}:1.1) arc ({e:.2f}:{a:.2f}:1.1);\n\\node[align=center] at ({mid:.2f}:2.5) {{S{s['seg']}\\\\{100*s['n']/tot:.1f}\\%}};\n"; a=e
b+=f"\\node[align=center] at (0,0) {{$N={tot}$}};\n\\end{{tikzpicture}}"
P.append(pan(b,"Donut chart of the segment shares.","donut"))
# 10 lollipop
sil=[(int(k),v) for k,v in r['silhouette'].items()]
b=f"\\addplot[ycomb,very thick,mark=*,mark size=3pt] coordinates {{{co(sil)}}};\n\\node[font=\\scriptsize,above] at (axis cs:4,{r['silhouette']['4']+0.008:.3f}) {{selected}};"
P.append(pan(axis("width=\\linewidth,height=5.3cm,ymin=0.3,ymax=0.46,xtick={2,...,7},xlabel={Number of clusters $k$},ylabel={Silhouette score},enlarge x limits=0.08",b),"Lollipop chart for choosing $k$; the maximum is at $k=4$ (axis starts at 0.3).","sil"))
pages.append(page(P)); P=[]
# 11 ROC (full width: both datasets)
show=[('LR','dashed,black!60'),('RF','dotted,black'),('GBT','solid,black!45'),('Hybrid','solid,black,very thick')]
b="\\begin{tikzpicture}\n"
for i,(nm,D) in enumerate((('C50',C),('Telco',W))):
    b+=f"\\begin{{axis}}[at={{({i*8.3}cm,0)}},width=7.6cm,height=5cm,xmin=0,xmax=1,ymin=0,ymax=1.02,title={{{nm}}},xlabel={{False positive rate}},ylabel={{True positive rate}},legend pos=south east,legend style={{font=\\tiny,draw=none}}]\n"
    for m,st in show:
        b+=f"\\addplot[{st},mark=none] coordinates {{{co(D['models'][m]['roc'])}}};\\addlegendentry{{{m} ({D['models'][m]['auc']:.3f})}}\n"
    b+="\\end{axis}\n"
b+="\\end{tikzpicture}"
P.append(pan(b,"ROC curves on the held-out test sets (area under the curve in brackets).","roc",'1'))
# 12 area gain
h=C['models']['Hybrid']['gain']; hw=W['models']['Hybrid']['gain']
b=(f"\\addplot[fill=black!25,draw=black,thick] coordinates {{{co(h)}}} \\closedcycle;\\addlegendentry{{C50}}\n"
   f"\\addplot[black,very thick,dashed] coordinates {{{co(hw)}}};\\addlegendentry{{Telco}}\n\\addplot[black,dotted] coordinates {{(0,0) (1,1)}};\\addlegendentry{{Random}}")
P.append(pan(axis("width=\\linewidth,height=5cm,xmin=0,xmax=1,ymin=0,ymax=1.02,xlabel={Share of customers contacted},ylabel={Share of churners reached},legend pos=south east,legend style={font=\\tiny}",b),"Cumulative gain area chart of the hybrid model.","gain"))
# 13 mosaic
b="\\begin{tikzpicture}[font=\\scriptsize]\n"
for i,(nm,D) in enumerate((('C50',C),('Telco',W))):
    tp,fn,fp,tn=D['models']['Hybrid']['cm']; x=i*3.9; N=tp+fn+fp+tn; wp=3.4*(tp+fn)/N; wp_d=max(wp,0.001)
    for x0,wd,up,lo,ul,ll in ((x,wp,tp,fn,'TP','FN'),(x+wp,3.4-wp,fp,tn,'FP','TN')):
        hu=3.6*up/(up+lo); su=80 if ul=='TP' else 45; sl=20 if ll=='FN' else 7
        b+=f"\\filldraw[fill=black!{su},draw=white] ({x0:.3f},3.6) rectangle ++({wd:.3f},{-hu:.3f});\\filldraw[fill=black!{sl},draw=white] ({x0:.3f},{3.6-hu:.3f}) rectangle ({x0+wd:.3f},0);\n"
    b+=f"\\node[above] at ({x+1.7},3.6) {{{nm}}};\\draw ({x},0) rectangle ++(3.4,3.6);\n"
    b+=f"\\node[align=center,anchor=north] at ({x+1.7},-0.05) {{TP {tp}, FN {fn}\\\\FP {fp}, TN {tn}}};\n"
b+="\\end{tikzpicture}"
P.append(pan(b,"Mosaic plots of the hybrid confusion matrices. Column width is the actual class share (churners left); the dark upper part is predicted churn.","mosaic"))
# 14 dumbbell
b=""
for d,(D,off,mark) in enumerate(((C,0.15,'*'),(W,-0.15,'square*'))):
    for i,m in enumerate(M):
        v=D['models'][m]; y=6-i+off
        b+=f"\\draw[black!50,thick] (axis cs:{v['cost05']:.3f},{y}) -- (axis cs:{v['cost_tuned']:.3f},{y});\\addplot[only marks,mark={mark},mark options={{fill=white}},forget plot] coordinates {{({v['cost05']:.3f},{y})}};\\addplot[only marks,mark={mark},mark options={{fill=black}},forget plot] coordinates {{({v['cost_tuned']:.3f},{y})}};\n"
P.append(pan(axis("width=0.9\\linewidth,height=5.3cm,xmin=0,xmax=0.9,ymin=-0.5,ymax=6.5,ytick={0,...,6},yticklabels={Hybrid,MLP,SVM,GBT,RF,DT,LR},xlabel={Expected cost per customer}",b),"Dumbbell chart: test cost at threshold 0.5 (white) and tuned threshold (black); circles C50, squares telco.","dumbbell"))
# 15 forest
b=""
for D,off,mark,col in ((C,0.15,'*','black'),(W,-0.15,'square*','black!55')):
    pts=' '.join(f"({D['models'][m]['cv_mean']:.4f},{6-i+off}) +- ({D['models'][m]['cv_sd']:.4f},0)" for i,m in enumerate(M))
    b+=f"\\addplot[only marks,mark={mark},color={col},error bars/.cd,x dir=both,x explicit] coordinates {{{pts}}};\n"
P.append(pan(axis("width=0.9\\linewidth,height=5.3cm,xmin=0.2,xmax=0.9,ymin=-0.5,ymax=6.5,ytick={0,...,6},yticklabels={Hybrid,MLP,SVM,GBT,RF,DT,LR},xlabel={Cross-validated F1 (mean $\\pm$ SD)}",b),"Forest plot of five-fold training F1 at each model's $t$; circles C50, squares telco (axis starts at 0.2; the hybrid's $t$ was chosen on these folds).","forest"))
pages.append(page(P))

# tables
def rows(D):
    return '\n'.join(f"{m} & {v['t']:.2f} & {100*v['acc']:.2f} & {100*v['prec']:.2f} & {100*v['rec']:.2f} & {100*v['f1']:.2f} & {v['auc']:.3f} & {v['cost']:.3f} & {v['cost_tuned']:.3f}\\\\" for m,v in D['models'].items())
T1=f"""\\begin{{table}}[!htbp]\\centering\\small
\\caption{{Datasets used.}}\\label{{tab:data}}
\\begin{{tabular}}{{@{{}}lrrrr@{{}}}}\\toprule Dataset & Customers & Churners & Train & Test\\\\\\midrule
C50 (\\texttt{{mlc\\_churn}}) & {C['n']} & {C['churn']} ({100*C['churn']/C['n']:.2f}\\%) & {C['n_train']} & {C['n_test']}\\\\
Telco (\\texttt{{wa\\_churn}}) & {W['n']} & {W['churn']} ({100*W['churn']/W['n']:.2f}\\%) & {W['n_train']} & {W['n_test']}\\\\\\bottomrule\\end{{tabular}}\\end{{table}}"""
T2="""\\begin{table}[!htbp]\\centering\\footnotesize\\setlength{\\tabcolsep}{4pt}
\\caption{Test-set results. Metrics use threshold $t$; the last column is the cost when every model is threshold-tuned on training folds. Precision, recall and F1 refer to the churn class.}\\label{tab:res}
\\begin{tabular}{@{}lcccccccc@{}}\\toprule Model & $t$ & Acc. (\\%) & Prec. (\\%) & Rec. (\\%) & F1 (\\%) & AUC & Cost & Tuned cost\\\\\\midrule
\\multicolumn{9}{@{}l}{\\textit{C50}}\\\\
"""+rows(C)+"\n\\midrule\\multicolumn{9}{@{}l}{\\textit{Telco}}\\\\\n"+rows(W)+"\n\\bottomrule\\end{tabular}\\end{table}"
desc=['Long tenure, high spend','Short tenure, high spend','Long tenure, low spend','Short tenure, low spend']
T3="\\begin{table}[!htbp]\\centering\\small\\caption{Behavioural segments (telco).}\\label{tab:seg}\n\\begin{tabular}{@{}llrrrrr@{}}\\toprule Segment & Description & $n$ & Tenure & Services & Charges (USD) & Churn (\\%)\\\\\\midrule\n"+'\n'.join(f"S{s['seg']} & {d} & {s['n']} & {s['R']:.1f} & {s['F']:.2f} & {s['M']:.2f} & {100*s['churn']:.1f}\\\\" for s,d in zip(S,desc))+"\n\\bottomrule\\end{tabular}\\end{table}"
esc=lambda s:s.replace('_','\\_')
T4="\\begin{table}[!htbp]\\centering\\small\\caption{Permutation importance of the hybrid model on the C50 test set (drop in average precision, five repeats).}\\label{tab:imp}\n\\begin{tabular}{@{}lrr@{}}\\toprule Feature & Mean & SD\\\\\\midrule\n"+'\n'.join(f"\\texttt{{{esc(n)}}} & {m:.3f} & {s:.3f}\\\\" for n,m,s in C['importance'])+"\n\\bottomrule\\end{tabular}\\end{table}"

h,hw=C['models']['Hybrid'],W['models']['Hybrid']
def best(D): m=min(M,key=lambda k:D['models'][k]['cost_tuned']); return m,D['models'][m]['cost_tuned']
bc,bw=best(C),best(W)
BASE="https://raw.githubusercontent.com/tidymodels/modeldata/00f1e0a7d1a08d38da02c09133f7f90b2efae318/data/"
doc=r"""\documentclass[11pt,a4paper]{article}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern}
\usepackage[margin=2cm]{geometry}
\usepackage{amsmath,booktabs,placeins}
\usepackage[font=footnotesize,labelfont=bf,skip=3pt]{caption}
\usepackage{tikz,pgfplots}
\usetikzlibrary{arrows.meta}
\usepgfplotslibrary{statistics}
\pgfplotsset{compat=1.18,every axis/.append style={tick label style={font=\scriptsize},label style={font=\scriptsize},title style={font=\footnotesize}}}
\usepackage{xurl}
\usepackage[hidelinks]{hyperref}
\title{Hybrid Cost-Sensitive Ensemble Classification and RFM-Based Behavioral Segmentation for Telecom Customer Churn Prediction: A Reproducible Python Workflow}
\author{Akey Sungheetha, G. Santhanamari, V. Sridhar and Rajesh Sharma R.}
\date{}
\begin{document}
\maketitle
\begin{abstract}
We evaluate a cost-sensitive soft-voting ensemble for churn prediction on two public telecom datasets and segment customers using proxies for recency, frequency and monetary value. A missed churner is assumed to cost five times a false alarm. """+f"""On the test sets the hybrid reaches a churn recall of {100*h['rec']:.1f}\\% (C50) and {100*hw['rec']:.1f}\\% (telco), with areas under the ROC curve of {h['auc']:.3f} and {hw['auc']:.3f}. Once single models receive the same threshold tuning, their costs are comparable to or slightly lower than the hybrid's. Four behavioural segments show churn rates from {100*min(s['churn'] for s in S):.1f}\\% to {100*max(s['churn'] for s in S):.1f}\\%."""+r"""
\end{abstract}
\section{Introduction}
Random forests \cite{breiman2001} and gradient boosting \cite{friedman2001} are established learners, and earlier work compared them with other classifiers for churn \cite{vafeiadis2015}. Because the two kinds of error have unequal costs, the decision threshold should reflect those costs \cite{elkan2001}.
\section{Data and method}
Table~\ref{tab:data} summarises the two datasets. The C50 data come from the MLC++ software and are documented by their distributor as artificial, based on claims similar to the real world. The second file is an IBM Watson Analytics telco sample. All experiments were run in Python with scikit-learn; no RapidMiner results are reported here.

The hybrid averages class-weighted random forest, histogram gradient boosting and logistic regression probabilities with weights 2:2:1. Its threshold $t$ minimises
\begin{equation}
\mathrm{Cost}(t)=\frac{5\,\mathrm{FN}(t)+\mathrm{FP}(t)}{N}
\end{equation}
on out-of-fold training predictions only. The telco file has no transaction dates, so true recency is unavailable: tenure, number of subscribed services and monthly charges serve as RFM-style proxies.
"""+T1+r"""
\section{Results}
"""+f"""Table~\\ref{{tab:res}} reports all models. With its own threshold the hybrid costs {h['cost']:.3f} (C50) and {hw['cost']:.3f} (telco) per customer. After equal tuning the lowest cost is {bc[1]:.3f} ({bc[0]}, C50) and {bw[1]:.3f} ({bw[0]}, telco), so the data do not show that the hybrid is superior. The higher recall comes with lower precision, especially on the telco data. Table~\\ref{{tab:imp}} lists the most influential C50 features.
"""+T2+T4+r"""
Figure~\ref{fig:waffle} shows churn falling as tenure grows. Figure~\ref{fig:calls} shows a sharp rise in churn from four service calls, Figure~\ref{fig:box} relates charges and contract type to churn, Figure~\ref{fig:corr} gives the linear associations, and Figure~\ref{fig:scatter} places the segments in the tenure--charges plane.
"""+pages[0]+r"""
Figure~\ref{fig:flow} summarises the workflow. The segments of Table~\ref{tab:seg} are profiled in Figure~\ref{fig:radar}, positioned in Figure~\ref{fig:bubble} and sized in Figure~\ref{fig:donut}; Figure~\ref{fig:sil} justifies their number. The silhouette values are moderate, so the segments are descriptive rather than sharply separated.
"""+T3+pages[1]+r"""
Ranking quality is shown by the ROC curves of Figure~\ref{fig:roc} and the gain chart of Figure~\ref{fig:gain}. Figure~\ref{fig:mosaic} displays the classification errors. Figure~\ref{fig:dumbbell} shows that threshold tuning accounts for much of the cost reduction, and Figure~\ref{fig:forest} shows the variation across folds.
"""+pages[2]+r"""
\FloatBarrier
\section{Conclusion}
The cost-sensitive hybrid identifies most churners in both datasets, but threshold-tuned single models achieve similar costs, so the choice of threshold matters at least as much as the ensemble. The cost ratio is an assumption, one split and seed were used for testing, one dataset is artificial and neither has transaction histories. Future work should use dated transactions for true RFM features and business-specific costs.

\section*{Data availability}
\begin{itemize}
\item C50 data: \url{"""+BASE+r"""mlc_churn.RData}; also listed at \url{https://www.openml.org/search?type=data&sort=runs&id=40701&status=active}.
\item Watson telco data: \url{"""+BASE+r"""wa_churn.rda}.
\end{itemize}
\section*{Code availability}
The executed notebook \texttt{churn\_experiment\_colab.ipynb}, which downloads both datasets and regenerates the results, accompanies this article. Repository: [insert GitHub URL after upload].

\begin{thebibliography}{9}
\bibitem{breiman2001} L. Breiman, ``Random forests,'' \emph{Machine Learning}, 45, 5--32, 2001.
\bibitem{friedman2001} J. H. Friedman, ``Greedy function approximation: a gradient boosting machine,'' \emph{Annals of Statistics}, 29, 1189--1232, 2001.
\bibitem{vafeiadis2015} T. Vafeiadis, K. I. Diamantaras, G. Sarigiannidis and K. C. Chatzisavvas, ``A comparison of machine learning techniques for customer churn prediction,'' \emph{Simulation Modelling Practice and Theory}, 55, 1--9, 2015.
\bibitem{elkan2001} C. Elkan, ``The foundations of cost-sensitive learning,'' in \emph{Proc. 17th IJCAI}, 973--978, 2001.
\end{thebibliography}
\end{document}
"""
open('churn_figures.tex','w').write(doc)
