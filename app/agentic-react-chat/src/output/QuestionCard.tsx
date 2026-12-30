import { c, e, m, useHeldState } from '@loyc/hydral/react';
import type {} from '@loyc/hydral-html';
import React, { useEffect, useState } from 'react';

import { Slot } from '../config.js';
import { reactive } from '../reactivity.js';
import { cx, makePartProps } from '../styles.js';
import { t } from '../translation.js';
import type { PartStyle, QuestionRecord } from '../types.js';
import { Preformatted } from './Preformatted.js';

/** Props for `QuestionCard`. */
export interface QuestionCardProps extends PartStyle {
    record: QuestionRecord;
    /** Called when the user submits an answer to a pending question. */
    onAnswer?: (questionId: string, answer: string, selectedOptions?: string[]) => void;
    /** Optional handler allowing the user to cancel a pending question. */
    onCancel?: (questionId: string) => void;
}

/** Interactive card for an agent `ask_user` question: single/multi-select options, optional
 *  free-text input, async indicator badge, live expiration countdown, and settled summary.
 *  Without `allowMultiple`, clicking an option answers at once. */
export const QuestionCard = reactive(function QuestionCard(p: QuestionCardProps) {
    const { record } = p;
    const [selected, setSelected] = useState<string[]>([]);
    const freeText = useHeldState('');
    const [remainingSec, setRemainingSec] = useState<number | undefined>(() =>
        computeRemainingSeconds(record.expiresAt, record.status),
    );

    useEffect(() => {
        if (record.status !== 'pending' || record.expiresAt === undefined) {
            setRemainingSec(undefined);
            return;
        }
        const expiresAt = record.expiresAt;
        const update = () => {
            setRemainingSec(Math.max(0, Math.ceil((expiresAt - Date.now()) / 1000)));
        };
        update();
        const timer = setInterval(update, 1000);
        return () => {
            clearInterval(timer);
        };
    }, [record.expiresAt, record.status]);

    if (isHiddenAfterAnswer(record)) {
        return null;
    }

    const allowFreeText = record.allowFreeText !== false;
    const hasOptions = Boolean(record.options && record.options.length > 0);
    const needsSubmit = allowFreeText || Boolean(record.allowMultiple);
    const trimmedText = freeText.get().trim();
    const canSubmit = selected.length > 0 || trimmedText.length > 0;

    return (
        <c.FlexCol
            {...makePartProps(
                p,
                cx('arc-question-card', `arc-question-${record.status}`,
                    record.source === 'harness' && 'arc-question-harness'),
            )}
            gap={10}
            htmlDiv={{ ['data-question-id' as string]: record.id, ['data-status' as string]: record.status }}
        >
            <c.FlexRow className="arc-question-header">
                <c.Div className="arc-question-prompt">{record.question}</c.Div>
                <c.FlexRow className="arc-question-badges" gap={6}>
                    {record.source === 'harness' && (
                        <m.Span className="arc-question-source" title={t('This question comes from the agent harness, '
                            + 'not from the model')}>
                            {t('Permission')}
                        </m.Span>
                    )}
                    {record.async && (
                        <m.Span className="arc-question-async-badge">
                            {t('Agent continues while waiting')}
                        </m.Span>
                    )}
                    {record.status === 'pending' && remainingSec !== undefined && (
                        <m.Span
                            className="arc-question-countdown"
                            aria-live="off"
                            htmlSpan={{ ['data-remaining-seconds' as string]: remainingSec }}
                        >
                            {t('Expires in {time}', { time: formatCountdown(remainingSec) })}
                        </m.Span>
                    )}
                </c.FlexRow>
            </c.FlexRow>
            {record.detail && <Preformatted className="arc-question-detail">{record.detail}</Preformatted>}

            {record.status === 'pending' ? (
                <c.FlexCol className="arc-question-form" gap={8}>
                    {hasOptions && (
                        <c.FlexRow
                            className="arc-question-options"
                            gap={6}
                            role="group"
                            aria-label={t('Options')}
                        >
                            {record.options!.map(option => {
                                const isSelected = selected.includes(option);
                                return (
                                    <m.Button
                                        key={option}
                                        aria-pressed={record.allowMultiple ? isSelected : undefined}
                                        className={cx(
                                            'arc-btn arc-question-option',
                                            isSelected && 'arc-question-option-selected',
                                        )}
                                        onClick={() => handleClickOption(option)}
                                    >
                                        {option}
                                    </m.Button>
                                );
                            })}
                        </c.FlexRow>
                    )}

                    {(needsSubmit || p.onCancel) && (
                        <c.FlexRow className="arc-question-reply" gap={6}>
                            {allowFreeText && (
                                <e.TextBox
                                    className="arc-question-input"
                                    label={t('Your answer')}
                                    labelPlacement="none"
                                    placeholder={hasOptions ? t('Or type an answer...') : t('Type an answer...')}
                                    value={freeText}
                                    onKeyDown={event => {
                                        if (event.key === 'Enter') {
                                            handleSubmit();
                                        }
                                    }}
                                />
                            )}
                            {needsSubmit && (
                                <m.Button
                                    className="arc-btn arc-btn-primary arc-question-submit"
                                    disabled={!canSubmit}
                                    onClick={handleSubmit}
                                >
                                    {t('Submit')}
                                </m.Button>
                            )}
                            {p.onCancel && (
                                <m.Button
                                    className="arc-btn arc-question-cancel"
                                    onClick={() => p.onCancel?.(record.id)}
                                >
                                    {t('Cancel')}
                                </m.Button>
                            )}
                        </c.FlexRow>
                    )}
                </c.FlexCol>
            ) : (
                <c.FlexRow className="arc-question-settled" gap={8}>
                    {renderSettledSummary(record)}
                </c.FlexRow>
            )}
            <Slot name="question.footer" />
        </c.FlexCol>
    );

    function handleClickOption(option: string) {
        if (record.allowMultiple) {
            setSelected(prev =>
                prev.includes(option) ? prev.filter(item => item !== option) : [...prev, option],
            );
        } else {
            submitAnswer([option]);
        }
    }

    function handleSubmit() {
        if (canSubmit) {
            submitAnswer(selected);
        }
    }

    function submitAnswer(options: string[]) {
        if (record.status === 'pending') {
            p.onAnswer?.(record.id, buildAnswerText(options, trimmedText), options.length > 0 ? options : undefined);
        }
    }
});

function isHiddenAfterAnswer(record: QuestionRecord): boolean {
    return record.status === 'answered'
        && Boolean(record.selectedOptions?.some(option => record.hideIfChosen?.includes(option)));
}

function computeRemainingSeconds(expiresAt: number | undefined, status: QuestionRecord['status']): number | undefined {
    if (status !== 'pending' || expiresAt === undefined) {
        return undefined;
    }
    return Math.max(0, Math.ceil((expiresAt - Date.now()) / 1000));
}

function formatCountdown(totalSeconds: number): string {
    if (totalSeconds < 60) {
        return `${totalSeconds}s`;
    }
    const mins = Math.floor(totalSeconds / 60);
    const secs = totalSeconds % 60;
    return secs > 0 ? `${mins}m ${secs}s` : `${mins}m`;
}

function buildAnswerText(selected: readonly string[], trimmedText: string): string {
    if (selected.length > 0 && trimmedText.length > 0) {
        return `${selected.join(', ')}: ${trimmedText}`;
    }
    if (trimmedText.length > 0) {
        return trimmedText;
    }
    return selected.join(', ');
}

function renderSettledSummary(record: QuestionRecord): React.ReactNode {
    if (record.status === 'answered') {
        const answerText = record.answer ?? record.selectedOptions?.join(', ') ?? '';
        return (
            <>
                <m.Span className="arc-question-status-label">{t('Answered')}</m.Span>
                {answerText && <m.Span className="arc-question-answer">{answerText}</m.Span>}
            </>
        );
    }
    if (record.status === 'timed_out') {
        return <m.Span className="arc-question-status-label">{t('Timed out')}</m.Span>;
    }
    return <m.Span className="arc-question-status-label">{t('Cancelled')}</m.Span>;
}
