-- SEC EDGAR 定期财报披露事件日历 (仅保留披露时间与报告期元数据)

CREATE TABLE IF NOT EXISTS filing_calendar (
    cik VARCHAR NOT NULL,       -- cik 编号
    accn VARCHAR NOT NULL,      -- SEC 申报受理, 唯一标识一次申报文件
    filed DATE NOT NULL,        -- 实际提交或者披露的日期
    form VARCHAR NOT NULL,      -- 申报表单类型
    report_date DATE,           -- 对应报告截止日期

    PRIMARY KEY (cik, accn)     -- 同一个公司的同一份申报只存一条记录, ON CONFLICT (cik, accn) DO UPDATE
);

CREATE INDEX IF NOT EXISTS idx_filing_calendar_cik_filed
    ON filing_calendar (cik, filed);

CREATE INDEX IF NOT EXISTS idx_filing_calendar_filed
    ON filing_calendar (filed);
