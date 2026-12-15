use crate::{
    db_management::DbManagement,
    traits::{DbManagementTrait, VlaModelDATrait},
};
use anyhow::Result;
use robot_common_lib::const_data::TableName;
use robot_db_objects::vla_model::VlaModel;
use rusqlite::{OptionalExtension, Row, named_params};
use std::sync::Arc;

const NOW: &str = "strftime('%Y-%m-%dT%H:%M:%S','now')";
const COLUMNS: &str = "id, profile_id, version, family, robot_id, display_name, notes, \
    is_enabled, size_bytes, source, created_at, updated_at";

pub struct VlaModelDA(pub Arc<DbManagement>);

fn read(row: &Row<'_>) -> rusqlite::Result<VlaModel> {
    Ok(VlaModel {
        id: row.get(0)?,
        profile_id: row.get(1)?,
        version: row.get(2)?,
        family: row.get(3)?,
        robot_id: row.get(4)?,
        display_name: row.get(5)?,
        notes: row.get(6)?,
        is_enabled: row.get(7)?,
        size_bytes: row.get(8)?,
        source: row.get(9)?,
        created_at: row.get(10)?,
        updated_at: row.get(11)?,
        ..Default::default()
    })
}

impl VlaModelDATrait for VlaModelDA {
    fn ensure_schema(&self) -> Result<bool> {
        robot_common_lib::logged_result!("ensure_vla_model_schema", {
            let table = TableName::VLA_MODELS;
            self.0.get_connection(true)?.execute_batch(&format!(
                "CREATE TABLE IF NOT EXISTS {table} (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    profile_id TEXT NOT NULL,
                    version TEXT NOT NULL,
                    family TEXT NOT NULL,
                    robot_id TEXT NOT NULL,
                    display_name TEXT,
                    notes TEXT,
                    is_enabled INTEGER NOT NULL DEFAULT 1,
                    size_bytes INTEGER NOT NULL DEFAULT 0,
                    source TEXT NOT NULL DEFAULT 'upload',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE (profile_id, version)
                );"
            ))?;
            Ok(true)
        })
    }

    fn list(&self) -> Result<Vec<VlaModel>> {
        robot_common_lib::logged_result!("list_vla_models", {
            let db = self.0.get_connection(false)?;
            let mut statement = db.prepare(&format!(
                "SELECT {COLUMNS} FROM {} ORDER BY profile_id, version",
                TableName::VLA_MODELS
            ))?;
            Ok(statement
                .query_map([], read)?
                .collect::<rusqlite::Result<Vec<_>>>()?)
        })
    }

    fn get(&self, id: i64) -> Result<Option<VlaModel>> {
        robot_common_lib::logged_result!("get_vla_model", {
            Ok(self
                .0
                .get_connection(false)?
                .query_row(
                    &format!(
                        "SELECT {COLUMNS} FROM {} WHERE id = :id",
                        TableName::VLA_MODELS
                    ),
                    named_params! {":id": id},
                    read,
                )
                .optional()?)
        })
    }

    fn find(&self, profile_id: &str, version: &str) -> Result<Option<VlaModel>> {
        robot_common_lib::logged_result!("find_vla_model", {
            Ok(self
                .0
                .get_connection(false)?
                .query_row(
                    &format!(
                        "SELECT {COLUMNS} FROM {} WHERE profile_id = :profile AND version = :version",
                        TableName::VLA_MODELS
                    ),
                    named_params! {":profile": profile_id, ":version": version},
                    read,
                )
                .optional()?)
        })
    }

    fn insert(&self, model: &VlaModel) -> Result<i64> {
        robot_common_lib::logged_result!("insert_vla_model", {
            let db = self.0.get_connection(true)?;
            db.execute(
                &format!(
                    "INSERT INTO {} (profile_id, version, family, robot_id, display_name, notes,
                        is_enabled, size_bytes, source, created_at, updated_at)
                     VALUES (:profile, :version, :family, :robot, :name, :notes,
                        :enabled, :size, :source, {NOW}, {NOW})",
                    TableName::VLA_MODELS
                ),
                named_params! {
                    ":profile": model.profile_id,
                    ":version": model.version,
                    ":family": model.family,
                    ":robot": model.robot_id,
                    ":name": model.display_name,
                    ":notes": model.notes,
                    ":enabled": model.is_enabled,
                    ":size": model.size_bytes,
                    ":source": model.source,
                },
            )?;
            Ok(db.last_insert_rowid())
        })
    }

    fn update(&self, model: &VlaModel) -> Result<usize> {
        robot_common_lib::logged_result!("update_vla_model", {
            Ok(self.0.get_connection(true)?.execute(
                &format!(
                    "UPDATE {} SET display_name = :name, notes = :notes, is_enabled = :enabled,
                        updated_at = {NOW} WHERE id = :id",
                    TableName::VLA_MODELS
                ),
                named_params! {
                    ":name": model.display_name,
                    ":notes": model.notes,
                    ":enabled": model.is_enabled,
                    ":id": model.id,
                },
            )?)
        })
    }

    fn delete(&self, id: i64) -> Result<usize> {
        robot_common_lib::logged_result!("delete_vla_model", {
            Ok(self.0.get_connection(true)?.execute(
                &format!("DELETE FROM {} WHERE id = :id", TableName::VLA_MODELS),
                named_params! {":id": id},
            )?)
        })
    }
}
