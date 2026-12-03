import { openDB, type DBSchema, type IDBPDatabase } from 'idb'
import type { Attempt, GradedQuestion, KnowledgeStat, MasterySnapshot, MistakeEntry, QuestionReviewStat, StudyAsset, StudySet } from '../../types'
import { summarizeScore } from '../grading/grader'
import { restoreQuestionType } from '../questions/questionTypes'

export async function reviseAttemptAssessment(attemptId: string, questionId: string, status: 'correct' | 'review' | 'wrong'): Promise<void> {
  const db = await getDb()
  const tx = db.transaction(['attempts', 'reviewStats'], 'readwrite')
  const attempt = await tx.objectStore('attempts').get(attemptId)
  const result = attempt?.results.find((item) => item.question.id === questionId)
  if (!attempt || !result) return
  const previousStatus = result.status
  result.status = status
  result.score = status === 'correct' ? 1 : 0
  result.detail = status === 'correct' ? '已自评为掌握' : status === 'wrong' ? '已自评为未掌握' : '保留为待复习'
  attempt.score = summarizeScore(attempt.results)
  await tx.objectStore('attempts').put(cloneForDb(attempt))
  const stat = await tx.objectStore('reviewStats').get(createReviewStatId(attempt.studySetId, questionId))
  if (stat?.lastAttemptAt === attempt.createdAt) {
    stat.correctCount += Number(status === 'correct') - Number(previousStatus === 'correct')
    stat.wrongCount += Number(status === 'wrong') - Number(previousStatus === 'wrong')
    stat.reviewCount += Number(status === 'review') - Number(previousStatus === 'review' || previousStatus === 'partial')
    stat.correctStreak = status === 'correct' ? Math.max(1, stat.correctStreak) : 0
    stat.lastStatus = status
    stat.lastScore = result.score
    stat.updatedAt = Date.now()
    await tx.objectStore('reviewStats').put(stat)
  }
  await tx.done
}

type ReviewDb = DBSchema & {
  studySets: {
    key: string
    value: StudySet
    indexes: {
      updatedAt: number
    }
  }
  attempts: {
    key: string
    value: Attempt
    indexes: {
      studySetId: string
      createdAt: number
    }
  }
  reviewStats: {
    key: string
    value: QuestionReviewStat
    indexes: {
      studySetId: string
      updatedAt: number
    }
  }
  assets: {
    key: string
    value: StudyAsset
    indexes: {
      studySetId: string
    }
  }
  knowledgeStats: {
    key: string
    value: KnowledgeStat
    indexes: {
      studySetId: string
    }
  }
  mistakes: {
    key: string
    value: MistakeEntry
    indexes: {
      studySetId: string
    }
  }
  snapshots: {
    key: string
    value: MasterySnapshot
    indexes: {
      studySetId: string
    }
  }
}

let dbPromise: Promise<IDBPDatabase<ReviewDb>> | null = null
const studySetRecordStores = ['attempts', 'reviewStats', 'assets', 'knowledgeStats', 'mistakes', 'snapshots'] as const

export async function saveStudySet(studySet: StudySet): Promise<void> {
  const db = await getDb()
  await db.put('studySets', cloneForDb(studySet))
}

export async function saveImportedStudySet(studySet: StudySet, assets: readonly StudyAsset[]): Promise<void> {
  if (assets.some((asset) => asset.studySetId !== studySet.id)) throw new Error('导入图片所属的题库不一致')
  const imported = cloneForDb(studySet)
  const db = await getDb()
  const tx = db.transaction(['studySets', 'assets'], 'readwrite')
  try {
    await Promise.all([
      tx.done,
      tx.objectStore('studySets').add(imported),
      ...assets.map((asset) => tx.objectStore('assets').add(asset)),
    ])
  } catch (error) {
    // A synchronous structured clone error also needs to abandon any queued writes.
    try { tx.abort() } catch { /* Already aborted or closed. */ }
    await tx.done.catch(() => {})
    throw error
  }
}

export async function listStudySets(): Promise<StudySet[]> {
  const db = await getDb()
  const sets = await db.getAllFromIndex('studySets', 'updatedAt')
  return sets.map((set) => ({ ...set, questions: set.questions.map(restoreQuestionType) })).sort((a, b) => b.updatedAt - a.updatedAt)
}

export async function deleteStudySet(studySetId: string): Promise<void> {
  const db = await getDb()
  const tx = db.transaction(['studySets', ...studySetRecordStores], 'readwrite')
  await Promise.all([
    tx.done,
    tx.objectStore('studySets').delete(studySetId),
    ...studySetRecordStores.map(async (name) => {
      const store = tx.objectStore(name)
      const keys = await store.index('studySetId').getAllKeys(studySetId)
      await Promise.all(keys.map((key) => store.delete(key)))
    }),
  ])
}

export async function saveAttempt(attempt: Attempt): Promise<void> {
  const db = await getDb()
  await db.put('attempts', cloneForDb(attempt))
}

export async function recordReviewStats(
  studySetId: string,
  results: GradedQuestion[],
  attemptedAt = Date.now(),
): Promise<void> {
  const db = await getDb()
  const tx = db.transaction('reviewStats', 'readwrite')
  const store = tx.objectStore('reviewStats')

  for (const result of results) {
    const id = createReviewStatId(studySetId, result.question.id)
    const previous = await store.get(id)
    const isCorrect = result.status === 'correct'
    const isReview = result.status === 'partial' || result.status === 'review'
    const isWrong = result.status === 'wrong'

    const next: QuestionReviewStat = {
      id,
      studySetId,
      questionId: result.question.id,
      attempts: (previous?.attempts ?? 0) + 1,
      correctCount: (previous?.correctCount ?? 0) + (isCorrect ? 1 : 0),
      reviewCount: (previous?.reviewCount ?? 0) + (isReview ? 1 : 0),
      wrongCount: (previous?.wrongCount ?? 0) + (isWrong ? 1 : 0),
      correctStreak: isCorrect ? (previous?.correctStreak ?? 0) + 1 : 0,
      lastStatus: result.status,
      lastScore: result.score,
      lastAttemptAt: attemptedAt,
      updatedAt: attemptedAt,
    }

    await store.put(next)
  }

  await tx.done
}

export async function listAttempts(studySetId: string): Promise<Attempt[]> {
  const db = await getDb()
  const attempts = await db.getAllFromIndex('attempts', 'studySetId', studySetId)
  return attempts.sort((a, b) => b.createdAt - a.createdAt)
}

export async function listReviewStats(studySetId: string): Promise<QuestionReviewStat[]> {
  const db = await getDb()
  const stats = await db.getAllFromIndex('reviewStats', 'studySetId', studySetId)
  return stats.sort((a, b) => b.updatedAt - a.updatedAt)
}

export async function saveStudyAssets(assets: StudyAsset[]): Promise<void> {
  if (!assets.length) return
  const db = await getDb()
  const tx = db.transaction('assets', 'readwrite')
  await Promise.all(assets.map((asset) => tx.objectStore('assets').put(asset)))
  await tx.done
}

export async function listStudyAssets(studySetId: string): Promise<StudyAsset[]> {
  const db = await getDb()
  return db.getAllFromIndex('assets', 'studySetId', studySetId)
}

export async function deleteStudyAssets(studySetId: string): Promise<void> {
  const db = await getDb()
  const tx = db.transaction('assets', 'readwrite')
  const index = tx.objectStore('assets').index('studySetId')
  let cursor = await index.openCursor(studySetId)

  while (cursor) {
    await cursor.delete()
    cursor = await cursor.continue()
  }

  await tx.done
}

export async function listKnowledgeStats(studySetId: string): Promise<KnowledgeStat[]> {
  const db = await getDb()
  return db.getAllFromIndex('knowledgeStats', 'studySetId', studySetId)
}

export async function saveKnowledgeStat(stat: KnowledgeStat): Promise<void> {
  const db = await getDb()
  await db.put('knowledgeStats', cloneForDb(stat))
}

export async function listMistakes(studySetId: string): Promise<MistakeEntry[]> {
  const db = await getDb()
  return db.getAllFromIndex('mistakes', 'studySetId', studySetId)
}

export async function saveMistakes(entries: MistakeEntry[]): Promise<void> {
  if (!entries.length) return
  const db = await getDb()
  const tx = db.transaction('mistakes', 'readwrite')
  await Promise.all(entries.map((entry) => tx.objectStore('mistakes').put(cloneForDb(entry))))
  await tx.done
}

export async function deleteMistake(id: string): Promise<void> {
  const db = await getDb()
  await db.delete('mistakes', id)
}

export async function listSnapshots(studySetId: string): Promise<MasterySnapshot[]> {
  const db = await getDb()
  const snapshots = await db.getAllFromIndex('snapshots', 'studySetId', studySetId)
  return snapshots.sort((a, b) => a.at - b.at)
}

export async function saveSnapshot(snapshot: MasterySnapshot): Promise<void> {
  const db = await getDb()
  await db.put('snapshots', cloneForDb(snapshot))
}

export function createKnowledgeStatId(studySetId: string, knowledgeId: string): string {
  return `${studySetId}::${knowledgeId}`
}

export async function clearStudySets(): Promise<void> {
  const db = await getDb()
  const tx = db.transaction(['studySets', ...studySetRecordStores], 'readwrite')
  await Promise.all([
    tx.done,
    tx.objectStore('studySets').clear(),
    ...studySetRecordStores.map((name) => tx.objectStore(name).clear()),
  ])
}

async function getDb(): Promise<IDBPDatabase<ReviewDb>> {
  dbPromise ??= openDB<ReviewDb>('review-slide-tool', 5, {
    upgrade(db) {
      if (!db.objectStoreNames.contains('studySets')) {
        const studySets = db.createObjectStore('studySets', { keyPath: 'id' })
        studySets.createIndex('updatedAt', 'updatedAt')
      }

      if (!db.objectStoreNames.contains('attempts')) {
        const attempts = db.createObjectStore('attempts', { keyPath: 'id' })
        attempts.createIndex('studySetId', 'studySetId')
        attempts.createIndex('createdAt', 'createdAt')
      }

      if (!db.objectStoreNames.contains('reviewStats')) {
        const reviewStats = db.createObjectStore('reviewStats', { keyPath: 'id' })
        reviewStats.createIndex('studySetId', 'studySetId')
        reviewStats.createIndex('updatedAt', 'updatedAt')
      }

      if (!db.objectStoreNames.contains('assets')) {
        const assets = db.createObjectStore('assets', { keyPath: 'id' })
        assets.createIndex('studySetId', 'studySetId')
      }

      if (!db.objectStoreNames.contains('knowledgeStats')) {
        const knowledgeStats = db.createObjectStore('knowledgeStats', { keyPath: 'id' })
        knowledgeStats.createIndex('studySetId', 'studySetId')
      }

      if (!db.objectStoreNames.contains('mistakes')) {
        const mistakes = db.createObjectStore('mistakes', { keyPath: 'id' })
        mistakes.createIndex('studySetId', 'studySetId')
      }

      if (!db.objectStoreNames.contains('snapshots')) {
        const snapshots = db.createObjectStore('snapshots', { keyPath: 'id' })
        snapshots.createIndex('studySetId', 'studySetId')
      }
    },
  })

  return dbPromise
}

function createReviewStatId(studySetId: string, questionId: string): string {
  return `${studySetId}::${questionId}`
}

function cloneForDb<T>(value: T): T {
  return JSON.parse(JSON.stringify(value)) as T
}
