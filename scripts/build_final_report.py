"""Build the November report from the frozen campaign and separate offline audit."""
from pathlib import Path
import json
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/fittsbench-report-mpl')
import pandas as pd
import numpy as np
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT=Path(__file__).resolve().parents[1]
RESULTS=ROOT/'experiments/glm-recheck-2026-11-07/results'
AUDIT=ROOT/'results/final-audit-2026-11-07'
OUTPUT=ROOT/'deliverables/FittsBench_Final_Report.docx'
NAMES={'anthropic/claude-opus-5.5':'Claude Opus 5.5',
       'deepseek/deepseek-v4.1-flash-1017':'DeepSeek V4.1 Flash 1017',
       'google/gemini-4-argon':'Gemini 4 Argon',
       'moonshotai/kimi-k3.1-pro':'Kimi K3.1 Pro',
       'openai/gpt-6.1-sol':'GPT-6.1 Sol','z-ai/glm-5.3-flash':'GLM 5.3 Flash'}
def read(name): return pd.read_csv(RESULTS/(name+'.csv'))
r2=read('table3_rq2_calibration')
averages=r2.groupby(['dataset','model','n_anchors']).primary_mae.mean()
audit=json.loads((AUDIT/'audit.json').read_text())
assert audit['audit']['passed'] and audit['audit']['cells']==915

doc=Document()
s=doc.sections[0]
s.page_width=Inches(8.5);s.page_height=Inches(11)
s.top_margin=Inches(.65);s.bottom_margin=Inches(.65)
s.left_margin=Inches(.8);s.right_margin=Inches(.8)
s.header_distance=Inches(.25);s.footer_distance=Inches(.3)
for name,size in [('Normal',11),('Title',24),('Subtitle',12),('Heading 1',17),('Heading 2',12),('Caption',9)]:
    style=doc.styles[name]
    style.font.name='Calibri'
    style.font.size=Pt(size)
    style.font.color.rgb=RGBColor(0,0,0)
    style.paragraph_format.space_after=Pt(7)
    if name.startswith('Heading'):
        style.font.bold=True;style.paragraph_format.space_before=Pt(9)
        style.paragraph_format.keep_with_next=True
doc.styles['Normal'].paragraph_format.line_spacing=1.05
doc.styles['Caption'].font.italic=True
doc.styles['Caption'].paragraph_format.keep_with_next=False
for style in doc.styles:
    for border in list(style.element.iter(qn('w:pBdr'))):
        border.getparent().remove(border)
doc.core_properties.title='FittsBench Final Benchmark Report'
doc.core_properties.author='Ansh Tyagi'
doc.core_properties.subject='Audited six model pointing benchmark and exploratory touch comparisons'
s.header.paragraphs[0].text='FittsBench   |   Final benchmark report   |   November 2026'
s.header.paragraphs[0].style='Caption'
footer=s.footer.paragraphs[0];footer.alignment=WD_ALIGN_PARAGRAPH.CENTER
field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');footer._p.append(field)
text_export=[]
def p(text,style=None):
    text_export.append(text+'\n')
    return doc.add_paragraph(text,style)
def h(text,page=False):
    text_export.append('\n## '+text+'\n')
    heading=doc.add_paragraph(text,'Heading 1')
    heading.paragraph_format.page_break_before=page
def sub(text): doc.add_paragraph(text,'Heading 2');text_export.append('\n### '+text+'\n')
def table(headers,rows,widths=None):
    t=doc.add_table(rows=1,cols=len(headers));t.autofit=False
    t.style='Table Grid'
    if widths:
        for column,width in zip(t.columns,widths):column.width=Inches(width)
    for i,label in enumerate(headers):t.rows[0].cells[i].text=str(label)
    repeat=OxmlElement('w:tblHeader');t.rows[0]._tr.get_or_add_trPr().append(repeat)
    for values in rows:
        for cell,value in zip(t.add_row().cells,values):cell.text=str(value)
    for ri,row in enumerate(t.rows):
        cant=OxmlElement('w:cantSplit');row._tr.get_or_add_trPr().append(cant)
        for ci,cell in enumerate(row.cells):
            if widths:cell.width=Inches(widths[ci])
            for para in cell.paragraphs:
                para.paragraph_format.space_before=Pt(3);para.paragraph_format.space_after=Pt(3)
                for run in para.runs:
                    run.font.size=Pt(9);run.bold=ri==0
            if ri==0:
                shade=OxmlElement('w:shd');shade.set(qn('w:fill'),'E8E8E8');cell._tc.get_or_add_tcPr().append(shade)
    borders=OxmlElement('w:tblBorders')
    for side in ['top','left','bottom','right','insideH','insideV']:
        edge=OxmlElement('w:'+side);edge.set(qn('w:val'),'single');edge.set(qn('w:sz'),'4');edge.set(qn('w:color'),'BBBBBB');borders.append(edge)
    t._tbl.tblPr.append(borders)
    text_export.append('| '+' | '.join(headers)+' |\n'+'\n'.join('| '+' | '.join(map(str,row))+' |' for row in rows)+'\n')
    doc.add_paragraph().paragraph_format.space_after=Pt(0)
def figure(path,caption,width=6.65):
    para=doc.add_paragraph();para.alignment=WD_ALIGN_PARAGRAPH.CENTER
    para.paragraph_format.keep_with_next=True
    pic=para.add_run().add_picture(str(path),width=Inches(width))
    pic._inline.docPr.set('descr',caption)
    p(caption,'Caption')
def equation(name,width):
    para=doc.add_paragraph();para.alignment=WD_ALIGN_PARAGRAPH.CENTER
    def node(tag,*children):
        out=OxmlElement('m:'+tag)
        for child in children:out.append(child)
        return out
    def text(value):
        t=OxmlElement('m:t');t.set(qn('xml:space'),'preserve');t.text=value
        return node('r',t)
    def squared(value):return node('sSup',node('e',text(value)),node('sup',text('2')))
    def fraction(top,*bottom):return node('f',node('num',text(top)),node('den',*bottom))
    def radical(*children):
        hidden=OxmlElement('m:degHide');hidden.set(qn('m:val'),'1')
        return node('rad',node('radPr',hidden),node('deg'),node('e',*children))
    if name in ['shannon','ffitts']:
        denominator=[text('W')] if name=='shannon' else [radical(squared('W'),text('−'),squared('c'))]
        terms=[text('T = a + b '),node('sSub',node('e',text('log')),node('sub',text('2'))),text('(1 + '),fraction('A',*denominator),text(')')]
        if name=='ffitts':terms.append(text(';   0 ≤ c < min(W)'))
    else:
        terms=[squared('σ'),text('(W) = α'),squared('W'),text(' + '),node('sSubSup',node('e',text('σ')),node('sub',text('a')),node('sup',text('2'))),text(';   P(hit | W) = erf('),fraction('W',text('2'),radical(text('2'),squared('σ'),text('(W)'))),text(')')]
    para._p.append(node('oMathPara',node('oMath',*terms)))

assert (AUDIT/'public_calibration.png').exists(), 'Run final_audit.py first'

p('FittsBench Final Benchmark Report','Title')
p('Language models as predictors of human pointing performance','Subtitle')
p('Ansh Tyagi · Stony Brook University\nProtocol 4 · Data and results frozen on 7 November 2026')
h('Abstract')
p('FittsBench evaluates whether language models can predict aggregate human pointing time from target geometry, device and task instructions. The completed campaign contains 915 successful cells across six models, two published datasets and pooled phone and trackpad recordings, with three repeated calls per configuration. Human calibration anchors often reduce error, but they do not make language models consistently more accurate than a Fitts-law baseline trained on the same anchors. On the two published datasets, the language-model configuration beats that baseline in only 10 of 48 three- or five-anchor comparisons. This is a descriptive count, not a significance test.')
p('The representation experiment, restricted to GPT-6.1 Sol, finds lower error for structured data than for rendered interfaces. Optional analyses cover off-grid model-generated references, TouchML spatial accuracy, and new held-out phone tests of Finger-Fitts and Dual Gaussian models. Finger-Fitts provides no improvement over ordinary Fitts in these phone data; a simple empirical success-rate baseline outperforms the Gaussian accuracy models. These results support using calibrated estimates as screening aids while retaining measured human data and classical baselines.')
h('Research questions')
for text in ['RQ1  How accurately do models predict recorded human timing without measured examples?',
             'RQ2  How do one, three or five measured anchors change prediction error relative to baselines with the same information?',
             'RQ3  How does the representation of the same pointing conditions affect predictions?']:
    p(text,'List Bullet')
p('The benchmark predicts condition means. It does not generate validated synthetic participants, establish causal motor mechanisms, or demonstrate that a model has or has not memorized a published dataset. All headline results refer to this completed campaign, not the superseded September pilot report.')

h('1 Data and measurement',True)
table(['Source','Conditions','Observation base','Recorded outcome'],[
 ['MacKenzie stylus [1]','16','Published Table 1 means','Movement time and error rate'],
 ['PDD mouse [2]','8','12 participants; 7,732 retained trajectories','Click-to-click interval'],
 ['Collected phone','6','8 participant codes; 720 recorded taps','Recorded pointing interval and hit'],
 ['Collected trackpad','6','9 participant codes; 810 recorded taps','Recorded pointing interval and hit'],
 ['TouchML [7]','4 types × 2 postures','24 participants; 153,600 taps','Touch location and spatial accuracy']], [1.35,.9,2.4,2.25])
p('MacKenzie geometry uses experimental units of eight pixels each. The benchmark prompts use those pixels; no physical millimetre conversion is available. Recomputed original-Fitts coefficients are 53.725 ms and 147.850 ms/bit, with r = 0.992111. The Shannon fit is 81.365 + 172.836 times the index of difficulty, with r = 0.995051. The table mean is 645.125 ms and mean error is 3.600%. These checks reproduce the rounded published summaries [1].')
p('PDD uses published physical distances of 212 and 353 mm at four nominal Shannon IDs. Durations are reconstructed from sample-index differences at the inherited 500 Hz time base, or two milliseconds per sample. This time base was not remeasured. The primary endpoint is click to click; threshold-onset to click is a separate sensitivity outcome. The primary means weight the 12 participants equally. Pooling trajectories instead changes individual condition means by at most 0.869 ms. Retained trajectories do not provide a complete denominator for an empirical PDD error rate [2, 3].')
sub('Collected sessions and pooling')
p('The collection contains 17 distinct sessions and 1,530 recorded attempts. Each session contributes 15 attempts to each of six amplitude-width combinations: amplitudes 32 and 48 mm, widths 4, 8 and 12 mm, with a fixed 24 mm target height. Credit-card calibration supplies each session’s pixels per millimetre. We retain recorded misses and interruptions, exclude practice, average sessions within a recorded participant code, then give codes equal weight within each device.')
p('The earlier and later collections are pooled within device. Their metadata records differences in practice and validated starting presses, so the pooled dependent variable is labelled recorded pointing-task interval rather than claiming an identical movement-time boundary. Phone posture includes seven thumb sessions and one index-finger session. Participant codes are not independently verified identities; the two known pilot codes across devices belong to one person. Device counts must not be added to claim 17 independent people.')
p('The paired sensitivity archive removes only trackpad session P-1GJN7I. It retains 16 sessions and 1,440 attempts. Its phone observations are exactly identical to the full archive. No other session is removed in either analysis.')

h('2 Experiment design and scoring',True)
table(['Model identifier suffix','Pinned served provider','Final cells'],[
 [model.split('/')[1],provider,str(165 if model.startswith('openai/') else 150)]
 for model,provider in zip(NAMES,['Anthropic','Fireworks','Google AI Studio','Moonshot AI','OpenAI','Fireworks'])], [3.9,1.8,1.2])
p('The main timing matrix is six datasets × six models × four anchor levels × two prompt versions × three repeats = 864 cells. The six datasets are MacKenzie, PDD and the including/excluding variants for each collected device. An additional 36 off-grid cells, nine representation cells and six error-rate cells bring the total to 915. A cell is one saved successful response; it is not the total number of HTTP attempts made during retries.')
p('Two semantically equivalent prompts supply geometry, device and task instructions and request condition-keyed JSON. The anchor levels are k = 0, 1, 3 and 5. Anchors and scored conditions are disjoint. The frozen split seed is 518; every model receives the same anchors within a dataset. Three fresh calls are retained for each configuration. The canonical requests and response records preserve prompt text, response text, provider, model identity, parameters and usage.')
p('The final routes are consistent within all 305 three-repeat configurations; Google and Google AI Studio are normalized as labels for the same endpoint. Provider fallbacks were disabled. Model replacements and bounded restarts followed availability and parsing failures, not benchmark accuracy. GLM uses a larger 32,768-token ceiling and strict schema; the other final models use 8,192. Reasoning settings differ by model. This is a comparison of the recorded deployment configurations, not an equal-compute test.')
sub('Metrics and baselines')
equation('shannon',3.6)
p('The Shannon Fitts baseline fits an intercept and slope to the same measured anchors given to the LLM. A two-parameter fit is not identifiable from one anchor, so comparisons to this baseline begin at k = 3. Linear interpolation is supplementary and applies only to test conditions inside the anchor range; its subset scores are not compared as if they covered every held-out condition.')
p('Primary MAE averages absolute error within each call and then across its three repeats. It does not score an averaged prediction first. Report summary tables average the two prompts equally and retain separate datasets. Archived tables also supply RMSE, repeat SD, Spearman correlation and condition-bootstrap intervals. Those intervals describe variation over fixed scored conditions, not uncertainty over participants or model training. Collected k = 5 leaves one scored condition, so slope, correlation and a condition-bootstrap interval are undefined.')

h('3 Results on published timing data',True)
table(['Model','Stylus k0','Stylus k3','Stylus k5','Mouse k0','Mouse k3','Mouse k5'],[
 [NAMES[m]]+[f'{averages.loc[(d,m,k)]:.1f}' for d in ['mackenzie','pdd'] for k in [0,3,5]] for m in NAMES
]+[['Same-anchor Fitts','—','19.1','22.5','—','41.7','50.6']], [2.1,.8,.8,.8,.8,.8,.8])
p('Table 1. MAE in milliseconds, averaged over the two prompts and three calls per prompt. Each k scores the conditions not used as anchors. The table is descriptive; k changes both the information supplied and the held-out set.','Caption')
figure(AUDIT/'public_calibration.png','Figure 1. Calibration curves on the two published datasets. The one-anchor result is included; the Fitts baseline is defined only at three and five anchors.')
p('Zero-shot MAE spans 67.5–182.3 ms for stylus pointing and 83.7–311.3 ms for mouse pointing. Claude Opus 5.5 has the lowest prompt-averaged zero-shot error on both. With three anchors, GPT-6.1 Sol reaches 20.7 ms on stylus data and 41.7 ms on mouse data, close to the corresponding classical baseline. Five anchors do not improve every model: the scored subset also changes, so these curves cannot isolate a causal effect of adding examples.')
p('Across six models, two prompts, two published datasets and k = 3 or 5, LLM MAE is lower than same-anchor Fitts in 10 of 48 configurations. The baseline remains competitive despite using only two fitted coefficients. The selected three-anchor stylus split is relatively favorable to Fitts: its 19.1 ms error lies near the sixth percentile among 376 admissible splits. The equivalent PDD split is near the nineteenth percentile among 32. Split sensitivity was evaluated for the classical baseline only; it is not evidence that LLM rankings are stable under new splits.')

h('4 Results on collected pointing data',True)
table(['Model','Phone k0','Phone k3','Phone k5','Track k0','Track k3','Track k5'],[
 [NAMES[m]]+[f'{averages.loc[(d,m,k)]:.1f}' for d in ['collected_phone_including','collected_trackpad_including'] for k in [0,3,5]] for m in NAMES
]+[['Same-anchor Fitts','—','56.8','56.4','—','38.1','46.6']], [2.1,.8,.8,.8,.8,.8,.8])
p('Table 2. MAE in milliseconds using every collected session, averaged over prompts and repeats. “Track” means trackpad. Five-anchor values score only one remaining geometry.','Caption')
p('The zero-shot ordering changes with device. GPT-6.1 Sol has the lowest phone MAE, 67.2 ms, while Claude Opus 5.5 has the lowest trackpad MAE, 90.6 ms. With three anchors, Gemini reaches 43.8 ms on phone data, while GPT reaches 38.1 ms on trackpad data. There is no single model that is best in every dataset and calibration setting.')
p('One anchor worsens prompt-averaged phone MAE for every model. This may reflect the particular supplied condition, model responses and the changed scored set; it does not establish that a single anchor is generally harmful. At three anchors, eight of 12 phone model-prompt configurations beat same-anchor Fitts, compared with two of 12 trackpad configurations. The very low five-anchor errors should be interpreted cautiously because they test one condition only.')
sub('Including and excluding the flagged trackpad session')
table(['Trackpad variant','Recorded attempts','Mean interval ms','Miss rate'],[
 ['Including P-1GJN7I','810','815.35','6.05%'],
 ['Excluding P-1GJN7I','720','840.19','1.53%']], [2.6,1.4,1.5,1.4])
p('P-1GJN7I has 38 misses in 90 recorded attempts, a 42.2% miss rate. Removing it raises the average trackpad interval by 24.84 ms and lowers the overall miss rate by 4.52 percentage points. It is therefore a substantive speed-accuracy sensitivity, not a reason to silently delete the session. Both archives and both sets of model results are retained.')
p('At k = 3, GPT remains the lowest-error model after exclusion, at 45.5 ms; the other model rankings and errors change. The two variants use separately generated LLM calls, so differences mix changed measurements, changed calibration prompts and response variation. The phone source data is identical across variants: differences between their LLM scores cannot be attributed to removing the trackpad participant.')
p('These outcomes evaluate population-level condition means from this convenience sample. They do not show accurate individual prediction. The participant-held-out timing errors in Section 6 are much larger, illustrating the distinction between fitting a pooled curve and predicting a new person’s recorded times.')

h('5 Representation and error rate findings',True)
sub('Representation sensitivity for GPT 6 1 Sol')
rq3=read('table5_rq3_representation')
table(['PDD representation','Primary MAE ms'],[[label,f'{rq3[col+"_abs_error_ms"].mean():.2f}'] for col,label in [('structured','Structured data'),('natural_language','Natural language'),('rendered_interface','Rendered interface')]], [4.8,2.1])
p('Table 3. Eight PDD conditions and three calls per representation. Absolute errors are computed before repeat averaging.','Caption')
p('Structured data performs best in this small representation comparison, followed by prose. Rendered interfaces have much larger error, 354.10 ms. This result is specific to GPT-6.1 Sol, the chosen images and the recorded prompting protocol. It does not establish a general superiority of text over vision or explain whether scale interpretation, visual parsing or other factors caused the difference.')
sub('Equal difficulty does not imply identical observations')
p('For the four PDD distance pairs at approximately equal nominal ID, the observed large-distance minus small-distance intervals are +42.4, −12.3, −14.4 and −126.3 ms. The rounded physical widths also make actual Shannon IDs slightly unequal. Zero-shot mean absolute predicted pair gaps, averaged over the two prompts, range from 4.2 ms for GLM to 123.5 ms for DeepSeek. A nonzero pair gap is therefore a diagnostic of scale sensitivity, not by itself an error or proof of non-Fitts behavior. The archived pair table uses repeat-mean predictions rather than the primary per-call MAE metric.')
sub('Error rate transfer on MacKenzie')
err=read('table6_error_rate')
table(['Predictor','MAE in percentage points'],[
 ['GPT-6.1 Sol prompt v1',f'{err[err.prompt_version=="v1"].llm_abs_error_pct.mean():.3f}'],
 ['GPT-6.1 Sol prompt v2',f'{err[err.prompt_version=="v2"].llm_abs_error_pct.mean():.3f}'],
 ['Wobbrock transfer baseline',f'{err.wobbrock_abs_error_pct.mean():.3f}']], [4.8,2.1])
p('The error-rate task uses MacKenzie’s observed errors as ground truth. GPT’s error is lower than this Wobbrock implementation on the 16 published conditions, but the comparison has a structural limitation. The transfer baseline fits a Fitts reference to the same aggregate movement times and feeds those times into the error model. This constrains residuals and keeps predictions near the canonical four-percent region. It does not reproduce the independent speed manipulation used to validate the original model [4].')
p('Consequently, this is evidence about transfer to the available aggregate table, not a refutation of the Wobbrock model or a broad claim that language models predict human errors better. Error-rate inference was run for GPT only; the other five models were evaluated on timing.')

h('6 Exploratory Finger Fitts comparison',True)
p('The optional empirical extension uses all 720 phone attempts from eight recorded participant codes. It evaluates a new recorded participant at the same six geometries seen in training. Each of eight folds holds out one code, fits models on the other seven and scores the held-out participant’s six condition means. Misses remain in the timing outcome, matching the pooled analysis. This extension was designed after the main campaign and is exploratory, not preregistered.')
sub('Model choice and calibration boundary')
p('The original FFitts model subtracts independently estimated absolute finger variance from effective endpoint variance [5]. Our collector did not include a dedicated absolute-precision calibration task. We therefore test the published nominal-width Finger-Fitts-W-c variant [6, Equation 10], which estimates c from training data. We do not substitute an invented calibration value or use held-out endpoint dispersion as a predictor.')
equation('ffitts',5.7)
p('Distance A, target width W and c are in millimetres; predicted time is in milliseconds. For each candidate squared c, ordinary least squares fits a and b to the six training condition means. A bounded profile search includes c = 0 and keeps c below the narrowest width. The comparison uses the same training means for ordinary Shannon Fitts and a direct training-condition-mean predictor. No held-out times enter fitting or model selection.')
timing=pd.read_csv(AUDIT/'phone_timing_summary.csv')
table(['Model','Held-out participant MAE ms'],[[row.model,f'{row.mae_ms:.2f}']for row in timing.itertuples()], [4.8,2.1])
p('Table 4. Equal-weight mean over eight held-out participant codes and six conditions each. This predicts individual condition means and is not directly comparable with the LLM pooled-mean scores.','Caption')
p('Finger-Fitts selects c = 0 in all eight folds. It consequently reduces exactly to Shannon Fitts and produces the same 258.41 ms MAE. The training-condition-mean baseline reaches 262.27 ms. The paired Finger-Fitts minus Fitts difference is zero in every fold; a bootstrap would be degenerate at zero because the fitted predictions are identical. This does not prove that finger ambiguity is absent or that the models are equivalent in other studies.')
p('The result shows no useful extra curvature from the fitted Finger-Fitts parameter in this collection. The limited grid, mixed users and postures, and large individual differences constrain interpretation. The completed comparison uses the published variant and does not claim an exact replication of the original formulation.')
sub('Future work')
p('A future study could collect a dedicated finger-precision calibration task alongside a fresh pointing block, using the same participants, devices, fingers and postures. Independently measured endpoint dispersion would support an evaluation of the original calibration-based FFitts formulation [5]. This additional collection is optional future work, outside the completed benchmark and report scope; no further calibration sessions are required for the present analysis.')

h('7 Exploratory Dual Gaussian comparison',True)
p('All 133 phone misses are horizontal; no recorded tap falls outside the 24 mm target height. We therefore evaluate one-dimensional horizontal success using calibrated endpoint offsets. The target-side sign is reflected into movement direction, and no endpoints are trimmed. The zero-centred Dual Gaussian model represents variance as a width-dependent component plus an absolute floor [8, 9].')
equation('dual_gaussian',6.1)
p('For each held-out participant code, nonnegative variance parameters are fitted by Gaussian maximum likelihood to the other seven codes’ endpoint offsets. We compare a width-independent Gaussian fitted the same way and a training success rate for each width, smoothed as (hits + 1)/(attempts + 2). Every test probability is produced without using the held-out participant’s outcomes. This fitting choice is an exploratory adaptation, not a replication of the papers’ calibration procedures.')
accuracy=pd.read_csv(AUDIT/'phone_accuracy_summary.csv')
table(['Model','Brier score','Log loss','Rate MAE pp'],[[r.model,f'{r.brier:.4f}',f'{r.log_loss:.4f}',f'{r.rate_abs_error_pp:.2f}']for r in accuracy.itertuples()], [2.9,1.2,1.2,1.6])
p('Table 5. Lower is better. Brier and log loss score individual outcomes; rate MAE averages absolute participant-by-width success-rate errors, in percentage points.','Caption')
p('The empirical width-rate predictor is substantially better here. Dual Gaussian minus empirical Brier loss is 0.3423, with a descriptive participant-bootstrap 95% interval of 0.1446–0.5054 (20,000 resamples; seed 518). Folds share training observations and only eight codes are available, so this interval is not a formal population-level significance test. The Gaussian width term is zero in seven folds and adds almost nothing relative to a constant Gaussian.')
p('The fitted absolute variance floors, 108.5–228.0 mm², should not be interpreted as plausible finger-precision estimates. Two sessions, P-1KZWIK and P-1NM8IR, contain respectively 31 and 41 offsets larger than 12 mm; extremes reach approximately 50 mm. Such large off-centre observations and systematic shifts violate the intended near-target, centred Gaussian description. Their origin is not established from the JSON alone. They are retained and reported, not retrospectively removed to improve model fit.')
figure(AUDIT/'phone_comparisons.png','Figure 2. Held-out timing errors and mean out-of-fold accuracy curves. Overlapping aggregate curves can mask participant-level errors. Participant order follows the fold table.',6.1)

h('8 Off grid and TouchML analyses',True)
sub('Off grid predictions are a parametric stress test')
off=read('table_optional_offgrid_scores').pivot(index='model',columns='dataset',values='primary_mae')
table(['Model','Stylus proxy MAE ms','Mouse proxy MAE ms'],[[NAMES[m],f'{off.loc[m,"mackenzie"]:.1f}',f'{off.loc[m,"pdd"]:.1f}']for m in NAMES],[3.3,1.8,1.8])
p('Table 6. Twelve off-grid conditions per dataset, three calls per model and dataset, with no measured anchors. References are predictions of fitted human-data Fitts lines, not new human observations.','Caption')
p('The off-grid set perturbs geometry away from familiar round IDs. Claude has the lowest stylus-proxy error, while GPT has the lowest mouse-proxy error. These scores measure agreement with a parametric reference. They cannot establish generalization to unmeasured human behavior or rule out memorization of the original datasets. The reference table explicitly labels every value as a fit proxy.')
sub('TouchML spatial results')
touch=read('table_optional_touchml_accuracy')
table(['Target type and size px','Index finger success','Thumb success'],[[f'{kind} ({int(touch[touch.target_type==kind].targetW.iloc[0])} × {int(touch[touch.target_type==kind].targetH.iloc[0])})']+[f'{100*touch[(touch.target_type==kind)&(touch.posture==posture)].observed_hit_rate.iloc[0]:.2f}%' for posture in ['index_finger','thumb']]for kind in ['key','app','full_width']],[3.3,1.8,1.8])
p('Table 7. Descriptive success rates from the official TouchML database. Each posture-by-target group contains 19,200 taps.','Caption')
p('The local audit confirms 153,600 taps, 384 trials, 24 participants, two sessions and eight trial modes, matching the official 4 × 400 × 2 × 24 × 2 design [7]. Index-finger accuracy is higher than thumb accuracy in each displayed target category. This is a descriptive aggregate; it is not an inference that posture caused the difference or a participant-level test.')
p('Crosshair targets have zero width and height, and their hit flag is undefined, so they are excluded from accuracy percentages. Offsets use touch-up coordinates relative to target centres and remain in source pixels. Touch-down and touch-up timestamps do not supply the same movement-time endpoint as the main benchmark, so TouchML is not pooled into timing results. Its raw data stays local because no explicit licence file was found in the downloaded archive.')

h('9 Discussion and audit conclusions',True)
p('The strongest supported conclusion is that calibrated LLM estimates can approach a simple motor-model baseline on some aggregate pointing conditions, but neither model family nor calibration level dominates consistently. Accuracy depends on dataset, prompt, supplied examples and input representation. Classical same-anchor Fitts remains an essential reference rather than a hurdle that the benchmark has generally surpassed.')
p('The new touch-model comparisons add a negative but informative result: extra model complexity does not help the collected timing data, and a Gaussian endpoint assumption poorly describes the full phone collection. These findings are consistent with a gap between predicting a pooled mean and predicting individual outcomes. They do not invalidate the original touch models, which were developed under different controlled protocols and calibration procedures.')
sub('Audit checks completed')
table(['Check','Verified result'],[
 ['Frozen provenance','4,575 manifest hash entries match their source files'],
 ['Completed matrix','915 unique successful cells; 305 complete three-repeat configurations'],
 ['Prediction integrity','5,568 condition predictions linked to raw records and source truth'],
 ['Numerical checks','372 primary-score rows, 144 same-anchor fits and 56 representation/error scores recomputed'],
 ['Collected aggregation','All 24 device-condition-variant means recomputed'],
 ['Optional source check','TouchML table reproduced from the 153,600-tap database'],
 ['Verification suite','251 core tests; 25 collector tests and 9 subtests; new model self-checks pass']], [2.1,4.8])
p('The final success table reports the resolved matrix, not operational reliability. Earlier failures, provider changes and HTTP 429 retries remain in campaign records. One Kimi response was recovered offline by stripping a documented “id ” prefix from otherwise matching condition identifiers; values and raw response text were preserved. Superseded GLM provider records are excluded from the final comparison. A separate deduplicated historical-status export prevents the resolved zero-failure table from being misread as “no failures ever occurred.”')
p('The inherited cumulative spending ledger records $3.5832309698, including earlier trials and failed/retired configurations; this is not the cost of only the final 915 cells. This report update made no paid model calls. Model names and providers are those recorded during this campaign, without claiming an exhaustive or enduring state-of-the-art ranking.')
sub('Limits on use')
p('The benchmark is small, uses one frozen anchor split and only three model calls per configuration, and tests RQ3 and error rates on one model. Published-data familiarity cannot be excluded. Collected calibration is user supplied, identities are code based and collection procedures vary. High-miss sessions remain visible. Off-grid references are synthetic, and optional participant-held-out tests are exploratory. These constraints require a narrow conclusion: the results support a reproducible comparison and screening estimates, not replacement of human studies.')

h('10 Reproduction and references',True)
p('Canonical campaign: experiments/glm-recheck-2026-11-07. Its inputs, requests, manifest, runs and results are the frozen basis of this report. Separate audit outputs are in results/final-audit-2026-11-07. The older report and earlier campaigns remain archived; no raw collection or paid response was overwritten.')
p('Run scripts/final_audit.py with the core environment to reproduce integrity checks and the two exploratory phone comparisons. Run scripts/build_final_report.py with the bundled document Python runtime to rebuild this document. Equations are native Word math. These commands are offline. All report numbers resolve to the campaign tables or the new phone prediction and fold-parameter CSVs. The audit README records exact commands and interpretation boundaries.')
refs=[
 '[1] MacKenzie, I. S. 1992. Movement time prediction in human-computer interfaces. Graphics Interface, 140–150. https://doi.org/10.20380/GI1992.17',
 '[2] Müller, J., Oulasvirta, A., and Murray-Smith, R. 2017. Control theoretic models of pointing. ACM Transactions on Computer-Human Interaction 24(4), Article 27. https://doi.org/10.1145/3121431',
 '[3] Fischer, F. and collaborators. OFC4HCI repository. Loader and condition metadata cross-check used for the local Pointing Dynamics Dataset. https://github.com/fl0fischer/OFC4HCI',
 '[4] Wobbrock, J. O., Cutrell, E., Harada, S., and MacKenzie, I. S. 2008. An error model for pointing based on Fitts’ law. CHI, 1613–1622. https://doi.org/10.1145/1357054.1357306',
 '[5] Bi, X., Li, Y., and Zhai, S. 2013. FFitts law: Modeling finger touch with Fitts’ law. CHI, 1363–1372. https://doi.org/10.1145/2470654.2466180',
 '[6] Ko, Y.-J., Zhao, H., Ramakrishnan, I. V., Zhai, S., and Bi, X. 2021. Issues related to using Finger-Fitts law to model one-dimensional touch pointing tasks. Chinese CHI. https://doi.org/10.1145/3490355.3490360',
 '[7] Buschek, D. and Alt, F. 2015. TouchML: A machine learning toolkit for modelling spatial touch targeting behaviour. IUI. Official dataset and documentation: https://www.medien.ifi.lmu.de/touchml/',
 '[8] Bi, X. and Zhai, S. 2016. Predicting finger-touch accuracy based on the Dual Gaussian Distribution Model. UIST, 313–319. https://doi.org/10.1145/2984511.2984546',
 '[9] Yamanaka, S. and Usuba, H. 2020. Rethinking the Dual Gaussian Distribution Model for predicting touch accuracy in on-screen-start pointing tasks. Proceedings of the ACM on Human-Computer Interaction 4, ISS, Article 205.'
]
for ref in refs:p(ref)
p('Primary equation sources for the added comparisons were checked against the authors’ papers. Finger-Fitts uses the nominal-width free-parameter variant; Dual Gaussian uses the zero-centred variance law with a train-only maximum-likelihood fit. No claim in this report treats these adaptations as exact replications of the original studies.','Caption')

OUTPUT.parent.mkdir(exist_ok=True)
doc.save(OUTPUT)
(AUDIT/'report_text.md').write_text('\n'.join(text_export))
assert len(doc.tables)==12, len(doc.tables)
print(OUTPUT)
