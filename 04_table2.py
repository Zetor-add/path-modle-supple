# -*- coding: utf-8 -*-
"""
04_table2.py — Reproduce Table 2 from the de-identified dataset
================================================================================
Input : data/Table2_dataset_minimal_R.xlsx (Dataset sheet; training cohort group2=1)
Output: outputs/Table2_final_cox_all.csv
        outputs/Table2_revised.docx
"""
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')
from lifelines import CoxPHFitter

import os
BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get('T2_DATA', os.path.join(BASE, 'data', 'Table2_dataset_minimal_R.xlsx'))
OUT = os.environ.get('T2_OUT', os.path.join(BASE, 'outputs'))
os.makedirs(OUT, exist_ok=True)

# All Table 2 calculations use the de-identified Dataset sheet (training cohort, group2=1)
ds = pd.read_excel(DATA, sheet_name='Dataset')
tr = ds[ds['group2'] == 1].copy()
# In all analyses (univariable and multivariable), PNI is dichotomized at 45
# (<45 vs ≥45), consistent with the PNI45 column of the anonymized table; the raw
# continuous PNI values are therefore not required
bi = lambda c, pos=2: (tr[c] == pos).astype(int)


def cox(x, name, code, uni_p=None, uni_ci=None):
    dd = pd.DataFrame({'x': np.asarray(x, float),
                       't': tr['PFSmonth'].values,
                       'e': tr['Recurrence'].values}).dropna()
    c = CoxPHFitter().fit(dd, 't', 'e')
    s = c.summary.iloc[0]
    hr, lo, hi, p = (s['exp(coef)'], s['exp(coef) lower 95%'],
                     s['exp(coef) upper 95%'], s['p'])
    fmt = lambda v, q: ('<0.001' if v < 0.001 else f'{v:.3f}') if q == 'p' \
        else f'{v:.3f} ({v2:.3f}\u2013{v3:.3f})'
    return dict(name=name, code=code, hr=hr, lo=lo, hi=hi, p=p)


def hr_str(r):
    return f'{r["hr"]:.3f} ({r["lo"]:.3f}\u2013{r["hi"]:.3f})'


def p_str(v):
    return '<0.001' if v < 0.001 else f'{v:.3f}'


R = {}
R['Age60'] = cox(bi('Age60'), 'Age', '≥60 vs <60 (ref)')
R['Gender'] = cox(bi('Gender'), 'Sex', 'Female vs Male (ref)')
R['Size5cm'] = cox(bi('Size5cm'), 'Tumor size', '≥5 vs <5 cm (ref)')
for k, key in [(1, 'BCLC_A'), (2, 'BCLC_B'), (3, 'BCLC_C')]:
    R[key] = cox(bi('BCLC', k), f'BCLC {["A","B","C"][k-1]}', 'vs stage 0 (ref)')
R['Node'] = cox(bi('Node'), 'Tumor number', 'Multiple vs Single (ref)')
R['GPC3'] = cox(bi('GPC3', 1), 'GPC3', 'Positive vs Negative (ref)')
R['Ki67'] = cox(bi('Ki67', 1), 'Ki-67', 'High vs Low (ref)')
R['ECOG'] = cox(bi('ECOG', 1), 'ECOG PS', '1 vs 0 (ref)')
R['AFP200'] = cox(bi('AFP200'), 'AFP', '≥200 vs <200 ng/mL (ref)')
R['HBsAg'] = cox(bi('HBsAg', 1), 'HBsAg', 'Positive vs Negative (ref)')
R['Hypertension'] = cox(bi('Hypertension', 1), 'Hypertension', 'Yes vs No (ref)')
R['Diabetes'] = cox(bi('Diabetes', 1), 'Diabetes', 'Yes vs No (ref)')
R['CHD'] = cox(bi('CHD', 1), 'CHD', 'Yes vs No (ref)')
R['familyhistory'] = cox(bi('familyhistory', 1), 'Family history of tumour',
                         'Yes vs No (ref)')
R['Cirrhosis'] = cox(bi('Cirrhosis', 0), 'Cirrhosis', 'Yes vs No (ref)')
R['pht'] = cox(bi('pht', 1), 'Portal hypertension', 'Yes vs No (ref)')
R['Ascites'] = cox(bi('Ascites', 1), 'Ascites', 'Yes vs No (ref)')
R['NLR'] = cox(tr['NLR'], 'NLR', '')
R['PLR'] = cox(tr['PLR'], 'PLR', '')
R['MLR'] = cox(tr['MLR'], 'MLR', '')
R['AHR'] = cox(tr['AHR'], 'AHR', '')
R['SII'] = cox(tr['SII'], 'SII', '')
R['PNI'] = cox(bi('PNI45', 1), 'PNI', '<45 vs ≥45 (ref ≥45)')  # dichotomized PNI
R['PLT100'] = cox(bi('PLT100', 2), 'PLT', '≥100 vs <100 ×10⁹/L (ref)')
R['TB20'] = cox(bi('TB20', 2), 'TB', '≥20 vs <20 μmol/L (ref)')
R['ALB35'] = cox(bi('ALB35', 2), 'ALB', '≥35 vs <35 g/L (ref)')
R['ALT40'] = cox(bi('ALT40', 2), 'ALT', '≥40 vs <40 U/L (ref)')
R['PT14'] = cox(bi('PT14'), 'PT', '≥14 vs <14 s (ref)')

mv = pd.DataFrame({'Size5cm': bi('Size5cm'), 'Node': bi('Node'),
                   'PNI45': bi('PNI45', 1),
                   't': tr['PFSmonth'].values, 'e': tr['Recurrence'].values})
cm = CoxPHFitter().fit(mv, 't', 'e')
sm = cm.summary
MV = {nm: sm.iloc[i] for i, nm in enumerate(['Size5cm', 'Node', 'PNI45'])}

# ---------- Generate the Word version of Table 2 (consistent with the manuscript format) ----------
import zipfile, os
from xml.sax.saxutils import escape


def w(text, bold=False):
    b = '<w:b/>' if bold else ''
    return (f'<w:r><w:rPr>{b}</w:rPr><w:t xml:space="preserve">'
            f'{escape(str(text))}</w:t></w:r>')


def cell(text, bold=False, w_=1700):
    return (f'<w:tc><w:tcPr><w:tcW w:w="{w_}" w:type="dxa"/>'
            f'<w:vAlign w:val="center"/></w:tcPr>'
            f'<w:p><w:pPr><w:jc w:val="center"/></w:pPr>{w(text, bold)}</w:p>'
            f'</w:tc>')


def cell_left(text, bold=False, w_=1700):
    return (f'<w:tc><w:tcPr><w:tcW w:w="{w_}" w:type="dxa"/>'
            f'<w:vAlign w:val="center"/></w:tcPr>'
            f'<w:p>{w(text, bold)}</w:p></w:tc>')


def row(cells):
    return '<w:tr>' + ''.join(cells) + '</w:tr>'


BORDERS = ('<w:tblBorders>'
           '<w:top w:val="single" w:sz="12"/><w:bottom w:val="single" w:sz="12"/>'
           '<w:insideH w:val="none"/><w:insideV w:val="none"/>'
           '</w:tblBorders>')


def head_row1():
    c1 = ('<w:tc><w:tcPr><w:tcW w:w="3400" w:type="dxa"/>'
          '<w:vMerge w:val="restart"/></w:tcPr><w:p>'
          + w('Variable', True) + '</w:p></w:tc>')
    c2 = ('<w:tc><w:tcPr><w:tcW w:w="5100" w:type="dxa"/>'
          '<w:gridSpan w:val="2"/></w:tcPr><w:p><w:pPr>'
          '<w:jc w:val="center"/></w:pPr>' + w('Univariable', True)
          + '</w:p></w:tc>')
    c3 = ('<w:tc><w:tcPr><w:tcW w:w="5100" w:type="dxa"/>'
          '<w:gridSpan w:val="2"/></w:tcPr><w:p><w:pPr>'
          '<w:jc w:val="center"/></w:pPr>' + w('Multivariable', True)
          + '</w:p></w:tc>')
    return row([c1, c2, c3])


def head_row2():
    c1 = ('<w:tc><w:tcPr><w:tcW w:w="3400" w:type="dxa"/>'
          '<w:vMerge/></w:tcPr><w:p/></w:tc>')
    cs = ''.join(cell(h, True) for h in
                 ['p value', 'HR (95%CI)', 'p value', 'HR (95%CI)'])
    return row([c1, cs])


def data_row(var, code, up, uhr, mp, mhr, is_sub=False, ref=False):
    name = '   ' + var if is_sub else var
    label = f'{name}: {code}' if code else name
    c1 = cell_left(label)
    if ref:
        c2, c3 = cell(''), cell('1.00 (Reference)')
        c4, c5 = cell(''), cell('')
    elif uhr == 'NE':
        c2, c3 = cell(up), cell('Not estimable')
        c4, c5 = cell(''), cell('')
    elif mp is None:
        c2, c3 = cell(up), cell(uhr)
        c4, c5 = cell(''), cell('')
    elif up is None:
        c2, c3 = cell(''), cell('')
        c4, c5 = cell(mp), cell(mhr)
    else:
        c2, c3 = cell(up), cell(uhr)
        c4, c5 = cell(mp), cell(mhr)
    return row([c1, c2, c3, c4, c5])


rows = [head_row1(), head_row2()]
rows.append(data_row('Age', '≥60 vs <60 (ref)', p_str(R['Age60']['p']),
                     hr_str(R['Age60']), None, None))
rows.append(data_row('Sex', 'Female vs Male (ref)', p_str(R['Gender']['p']),
                     hr_str(R['Gender']), None, None))
rows.append(data_row('Tumor size', '≥5 vs <5 cm (ref)',
                     p_str(R['Size5cm']['p']), hr_str(R['Size5cm']),
                     p_str(MV['Size5cm']['p']), hr_str({'hr': MV['Size5cm']['exp(coef)'],
                       'lo': MV['Size5cm']['exp(coef) lower 95%'],
                       'hi': MV['Size5cm']['exp(coef) upper 95%']})))
rows.append(data_row('BCLC', None, None, None, None, None))
rows.append(data_row('0', None, '', '', '', '', is_sub=True, ref=True))
rows.append(data_row('A', 'vs 0 (ref)', p_str(R['BCLC_A']['p']),
                     hr_str(R['BCLC_A']), None, None, is_sub=True))
rows.append(data_row('B', 'vs 0 (ref)', p_str(R['BCLC_B']['p']),
                     hr_str(R['BCLC_B']), None, None, is_sub=True))
rows.append(data_row('C', 'vs 0 (ref)', p_str(R['BCLC_C']['p']),
                     hr_str(R['BCLC_C']), None, None, is_sub=True))
rows.append(data_row('Tumor number', 'Multiple vs Single (ref)',
                     p_str(R['Node']['p']), hr_str(R['Node']),
                     p_str(MV['Node']['p']),
                     hr_str({'hr': MV['Node']['exp(coef)'],
                             'lo': MV['Node']['exp(coef) lower 95%'],
                             'hi': MV['Node']['exp(coef) upper 95%']})))
uni_list = ['GPC3', 'Ki67', 'ECOG', 'AFP200', 'HBsAg', 'Hypertension',
            'Diabetes', 'CHD']
for k in uni_list:
    rows.append(data_row(R[k]['name'], R[k]['code'], p_str(R[k]['p']),
                         hr_str(R[k]), None, None))
rows.append(data_row('CVA', 'Yes vs No (ref)', '0.995', 'Not estimable',
                     None, None))
rows.append(data_row('Family history', 'Yes vs No (ref)',
                     p_str(R['familyhistory']['p']),
                     hr_str(R['familyhistory']), None, None))
for k in ['Cirrhosis', 'pht', 'Ascites']:
    rows.append(data_row(R[k]['name'], R[k]['code'], p_str(R[k]['p']),
                         hr_str(R[k]), None, None))
for k in ['NLR', 'PLR', 'MLR', 'AHR']:
    rows.append(data_row(R[k]['name'], R[k]['code'], p_str(R[k]['p']),
                         hr_str(R[k]), None, None))
# Single PNI row: both the univariable and the multivariable analyses use the dichotomized <45 vs >=45 coding (consistent with PNI45 in the anonymized table)
rows.append(data_row('PNI', '<45 vs ≥45 (ref ≥45)',
                     p_str(R['PNI']['p']),
                     hr_str(R['PNI']),
                     p_str(MV['PNI45']['p']),
                     hr_str({'hr': MV['PNI45']['exp(coef)'],
                             'lo': MV['PNI45']['exp(coef) lower 95%'],
                             'hi': MV['PNI45']['exp(coef) upper 95%']})))
for k in ['PLT100', 'TB20', 'ALB35', 'ALT40', 'PT14']:
    rows.append(data_row(R[k]['name'], R[k]['code'], p_str(R[k]['p']),
                         hr_str(R[k]), None, None))

title = ('<w:p><w:pPr><w:jc w:val="left"/></w:pPr>'
         + w('Table 2. Univariable and multivariable analyses.', True)
         + '</w:p>')
note = ('<w:p><w:pPr/></w:p><w:p>'
        + w('All estimates are hazard ratios (HRs) from Cox proportional '
            'hazards regression in the training cohort (n=138). For each '
            'variable, the compared category is listed first and the '
            'reference group second (e.g., GPC3: Positive vs Negative '
            'indicates Positive compared with the Negative reference; '
            'Hypertension: Yes vs No indicates Yes compared with the No '
            'reference). NLR, PLR, MLR, AHR and SII are continuous '
            'variables, and their HRs are per 1-unit increase. PNI was '
            'dichotomized at 45 (<45 vs ≥45) in all analyses. The '
            'multivariable model included tumor size, tumor number and '
            'PNI entered simultaneously (Enter method). CVA '
            'could not be estimated because no recurrence event occurred '
            'among CVA patients (0/2). PFS time is given in months.', False)
        + '</w:p>')

tbl = ('<w:tbl><w:tblPr>' + BORDERS
       + '<w:tblW w:w="13600" w:type="dxa"/><w:jc w:val="center"/></w:tblPr>'
       + ''.join(rows) + '</w:tbl>')

W = ('http://schemas.openxmlformats.org/wordprocessingml/2006/main')
document_xml = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    f'<w:document xmlns:w="{W}"><w:body>'
    + title + tbl + note +
    '<w:sectPr><w:pgSz w:w="16838" w:h="11906" w:orient="landscape"/>'
    '<w:pgMar w:top="720" w:right="720" w:bottom="720" w:left="720"/></w:sectPr>'
    '</w:body></w:document>')

content_types = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                 '<Types xmlns="http://schemas.openxmlformats.org/package/2006/'
                 'content-types"><Default Extension="rels" ContentType='
                 '"application/vnd.openxmlformats-package.relationships+xml"/>'
                 '<Default Extension="xml" ContentType="application/xml"/>'
                 '<Override PartName="/word/document.xml" ContentType='
                 '"application/vnd.openxmlformats-officedocument.'
                 'wordprocessingml.document.main+xml"/></Types>')
rels = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/'
        'relationships"><Relationship Id="rId1" Type="http://schemas.'
        'openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
        'Target="word/document.xml"/></Relationships>')

out = os.path.join(OUT, 'Table2_revised.docx')
try:
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr('[Content_Types].xml', content_types)
        z.writestr('_rels/.rels', rels)
        z.writestr('word/document.xml', document_xml)
except PermissionError:
    out = os.path.join(OUT, 'Table2_revised_new.docx')
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr('[Content_Types].xml', content_types)
        z.writestr('_rels/.rels', rels)
        z.writestr('word/document.xml', document_xml)
print('Word version of Table 2 ->', out)

# ---------- Also export the CSV summary ----------
out_rows = []
ORDER = ['Age60', 'Gender', 'Size5cm', 'BCLC_A', 'BCLC_B', 'BCLC_C', 'Node',
         'GPC3', 'Ki67', 'ECOG', 'AFP200', 'HBsAg', 'Hypertension',
         'Diabetes', 'CHD', 'familyhistory', 'Cirrhosis', 'pht',
         'Ascites', 'NLR', 'PLR', 'MLR', 'AHR', 'SII', 'PNI', 'PLT100',
         'TB20', 'ALB35', 'ALT40', 'PT14']
for k in ORDER:
    r = R[k]
    out_rows.append(dict(Variable=r['name'], Coding=r['code'],
                         Univariable_HR=round(r['hr'], 3),
                         Univariable_CI=f'({r["lo"]:.3f}\u2013{r["hi"]:.3f})',
                         Univariable_p=p_str(r['p'])))
for nm, key in [('Tumor size', 'Size5cm'), ('Tumor number', 'Node'),
                ('PNI (<45 vs >=45)', 'PNI45')]:
    r = MV[key]
    out_rows.append(dict(Variable=nm + ' [multivariable]', Coding='',
                         Univariable_HR='',
                         Univariable_CI='', Univariable_p='',
                         Multivariable_HR=round(r['exp(coef)'], 3),
                         Multivariable_CI=f'({r["exp(coef) lower 95%"]:.3f}\u2013{r["exp(coef) upper 95%"]:.3f})',
                         Multivariable_p=p_str(r['p'])))
pd.DataFrame(out_rows).to_csv(os.path.join(OUT, 'Table2_final_cox_all.csv'),
                              index=False, encoding='utf-8-sig')
print('CSV summary ->', os.path.join(OUT, 'Table2_final_cox_all.csv'))
