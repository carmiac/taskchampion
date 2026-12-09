#![cfg(all(feature = "server-local", feature = "iterative-tasks"))]

//! Two replicas closing the same iterative task before syncing, by completing or
//! lapsing it, converge on one successor. Where their changes conflict the later
//! close wins, even when it comes from a replica that has not synced for a while.

use pretty_assertions::assert_eq;
use std::collections::{BTreeSet, HashMap};
use taskchampion::storage::inmemory::InMemoryStorage;
use taskchampion::{Operations, Replica, Server, ServerConfig, Status, Task, Uuid};
use tempfile::TempDir;

type TestReplica = Replica<InMemoryStorage>;

/// Two replicas sharing a server, both holding the same daily fixed iterative
/// task. Returns the replicas, the server, the server's directory (which must
/// outlive the server) and the task's UUID.
async fn setup() -> anyhow::Result<(TestReplica, TestReplica, Box<dyn Server>, TempDir, Uuid)> {
    let mut rep1 = Replica::new(InMemoryStorage::new());
    let mut rep2 = Replica::new(InMemoryStorage::new());

    let tmp_dir = TempDir::new().expect("TempDir failed");
    let server_config = ServerConfig::Local {
        server_dir: tmp_dir.path().to_path_buf(),
    };
    let mut server = server_config.into_server().await?;

    let uuid = Uuid::new_v4();
    let mut ops = Operations::new();
    let mut t = rep1.create_task(uuid, &mut ops).await?;
    t.set_value("iter", Some("daily".into()), &mut ops)?;
    t.set_value("iter_type", Some("fixed".into()), &mut ops)?;
    t.set_due(Some(chrono::Utc::now()), &mut ops)?;
    t.set_status(Status::Iterative, &mut ops)?;
    rep1.commit_operations(ops).await?;
    rep1.sync(&mut server, false).await?;
    rep2.sync(&mut server, false).await?;

    Ok((rep1, rep2, server, tmp_dir, uuid))
}

/// Sync back and forth until both replicas have seen each other's changes, and
/// check that they hold identical tasks.
async fn converge(
    rep1: &mut TestReplica,
    rep2: &mut TestReplica,
    server: &mut Box<dyn Server>,
) -> anyhow::Result<HashMap<Uuid, Task>> {
    rep1.sync(server, false).await?;
    rep2.sync(server, false).await?;
    rep1.sync(server, false).await?;

    assert_eq!(
        rep1.all_task_data().await?,
        rep2.all_task_data().await?,
        "replicas should converge to the same tasks"
    );
    Ok(rep1.all_tasks().await?)
}

/// Wait until the clock has moved on, so that later changes have later timestamps.
/// Sync resolves conflicts by timestamp, and a tie would go to the other replica.
async fn tick() {
    let start = chrono::Utc::now();
    while chrono::Utc::now() <= start {
        tokio::time::sleep(std::time::Duration::from_millis(1)).await;
    }
}

async fn complete(rep: &mut TestReplica, uuid: Uuid) -> anyhow::Result<()> {
    let mut ops = Operations::new();
    let mut t = rep.get_task(uuid).await?.expect("task to complete");
    t.set_status(Status::Completed, &mut ops)?;
    rep.commit_operations(ops).await?;
    Ok(())
}

async fn lapse(rep: &mut TestReplica, uuid: Uuid) -> anyhow::Result<Uuid> {
    let mut ops = Operations::new();
    let mut t = rep.get_task(uuid).await?.expect("task to lapse");
    let successor = t.lapse(&mut ops)?.expect("successor");
    rep.commit_operations(ops).await?;
    Ok(successor)
}

#[tokio::test]
async fn concurrent_iterative_completion_converges() -> anyhow::Result<()> {
    let (mut rep1, mut rep2, mut server, _tmp_dir, uuid) = setup().await?;

    // Both replicas complete the same task before syncing again.
    complete(&mut rep1, uuid).await?;
    complete(&mut rep2, uuid).await?;

    let all = converge(&mut rep1, &mut rep2, &mut server).await?;
    assert_eq!(
        all.len(),
        2,
        "one completed + one successor, not a duplicate successor"
    );
    assert_eq!(all[&uuid].get_status(), Status::Completed);
    let successor = all
        .values()
        .find(|t| t.get_uuid() != uuid)
        .expect("successor should exist");
    assert_eq!(successor.get_status(), Status::Iterative);

    Ok(())
}

#[tokio::test]
async fn concurrent_iterative_completion_and_lapse_converge() -> anyhow::Result<()> {
    let (mut rep1, mut rep2, mut server, _tmp_dir, uuid) = setup().await?;

    // rep1 completes the occurrence, then rep2 lapses it, before syncing.
    complete(&mut rep1, uuid).await?;
    tick().await;
    let successor = lapse(&mut rep2, uuid).await?;

    let all = converge(&mut rep1, &mut rep2, &mut server).await?;
    assert_eq!(
        all.keys().copied().collect::<BTreeSet<_>>(),
        BTreeSet::from([uuid, successor])
    );
    // The later close wins, so the occurrence ends up Deleted.
    assert_eq!(all[&uuid].get_status(), Status::Deleted);
    assert_eq!(all[&successor].get_status(), Status::Iterative);

    Ok(())
}

/// Complete `s0` and then its successor on `rep`, syncing after each. Returns the
/// UUIDs of the first and second successors.
async fn complete_two(
    rep: &mut TestReplica,
    server: &mut Box<dyn Server>,
    s0: Uuid,
) -> anyhow::Result<(Uuid, Uuid)> {
    let mut successors = vec![];
    let mut current = s0;
    for _ in 0..2 {
        complete(rep, current).await?;
        rep.sync(server, false).await?;
        current = rep
            .all_tasks()
            .await?
            .into_values()
            .find(|t| t.get_status() == Status::Iterative)
            .expect("successor")
            .get_uuid();
        successors.push(current);
    }
    Ok((successors[0], successors[1]))
}

#[tokio::test]
async fn stale_lapse_overwrites_completion() -> anyhow::Result<()> {
    let (mut rep1, mut rep2, mut server, _tmp_dir, s0) = setup().await?;
    let (s1, s2) = complete_two(&mut rep1, &mut server, s0).await?;

    // rep2 has not synced since setup and lapses the first occurrence.
    tick().await;
    assert_eq!(lapse(&mut rep2, s0).await?, s1);
    let lapsed_end = rep2.get_task(s0).await?.expect("s0").get_timestamp("end");

    let all = converge(&mut rep1, &mut rep2, &mut server).await?;
    assert_eq!(all.len(), 3);
    // The stale lapse is newer, so it replaces the on-time completion of the
    // first occurrence.
    assert_eq!(all[&s0].get_status(), Status::Deleted);
    assert_eq!(all[&s0].get_timestamp("end"), lapsed_end);
    // Its copy of the successor writes the same `status` and `iter` rep1 first
    // wrote, which sync treats as no conflict, so rep1's completion of the
    // successor stands.
    assert_eq!(all[&s1].get_status(), Status::Completed);
    assert_eq!(all[&s1].get_value("iter"), None);
    assert_eq!(all[&s2].get_status(), Status::Iterative);

    Ok(())
}

#[tokio::test]
async fn stale_catch_up_overwrites_every_completion() -> anyhow::Result<()> {
    let (mut rep1, mut rep2, mut server, _tmp_dir, s0) = setup().await?;
    let (s1, s2) = complete_two(&mut rep1, &mut server, s0).await?;

    // rep2 has not synced since setup and lapses both occurrences to catch up.
    tick().await;
    assert_eq!(lapse(&mut rep2, s0).await?, s1);
    tick().await;
    assert_eq!(lapse(&mut rep2, s1).await?, s2);

    let all = converge(&mut rep1, &mut rep2, &mut server).await?;
    assert_eq!(all.len(), 3);
    assert_eq!(all[&s0].get_status(), Status::Deleted);
    assert_eq!(all[&s1].get_status(), Status::Deleted);
    assert_eq!(all[&s2].get_status(), Status::Iterative);

    Ok(())
}

#[tokio::test]
async fn stale_lapse_revives_ended_series() -> anyhow::Result<()> {
    let (mut rep1, mut rep2, mut server, _tmp_dir, uuid) = setup().await?;

    // rep1 ends the series by deleting its live occurrence.
    let mut ops = Operations::new();
    let mut t = rep1.get_task(uuid).await?.expect("task to delete");
    t.set_status(Status::Deleted, &mut ops)?;
    rep1.commit_operations(ops).await?;
    rep1.sync(&mut server, false).await?;

    // rep2 has not seen that, and its lapse creates a successor.
    tick().await;
    let successor = lapse(&mut rep2, uuid).await?;

    let all = converge(&mut rep1, &mut rep2, &mut server).await?;
    assert_eq!(all[&uuid].get_status(), Status::Deleted);
    assert_eq!(all[&successor].get_status(), Status::Iterative);

    Ok(())
}
